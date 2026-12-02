"""The FastAPI service: /predict for inference, /health and /drift for monitoring."""

import logging
import math
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response

from mlops_engine import admin, config
from mlops_engine.api.schemas import (
    DriftHistoryResponse,
    DriftResponse,
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
)
from mlops_engine.drift import check_drift
from mlops_engine.model_io import ModelLoadError, ModelNotFoundError, load_json, load_model
from mlops_engine.monitoring import read_history, record_drift_check

logger = logging.getLogger("mlops_engine.api")


class ServiceState:
    """Everything the running service remembers (in memory only)."""

    def __init__(self) -> None:
        self.model = None
        self.reference_stats: dict | None = None
        self.slow_threshold_hours: float = config.SLOW_THRESHOLD_HOURS
        self.started_monotonic = time.monotonic()
        self.started_at = datetime.now(timezone.utc)
        self.total_predictions = 0
        self.latencies_ms: deque[float] = deque(maxlen=500)
        self.recent_inputs: deque[dict] = deque(maxlen=config.DRIFT_WINDOW_SIZE)
        self.last_drift_record: float | None = None
        self.lock = threading.Lock()

    def record(self, row: dict, latency_ms: float) -> None:
        with self.lock:
            self.total_predictions += 1
            self.latencies_ms.append(latency_ms)
            self.recent_inputs.append(row)


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1)]


def create_app(model_path: Path | None = None, reference_path: Path | None = None) -> FastAPI:
    """Build the app. Paths can be overridden, which is how the tests use temporary models."""
    model_path = Path(model_path) if model_path else config.MODEL_PATH
    reference_path = Path(reference_path) if reference_path else config.REFERENCE_STATS_PATH
    metrics_path = model_path.parent / "metrics.json"
    history_path = model_path.parent / "drift_history.jsonl"
    alerts_path = model_path.parent / "alerts.log"

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state = ServiceState()
        try:
            state.model = load_model(model_path)
            logger.info("Model loaded from %s", model_path)
        except (ModelNotFoundError, ModelLoadError) as exc:
            logger.warning("Starting without a model: %s", exc)
        try:
            state.reference_stats = load_json(reference_path)
        except (ModelNotFoundError, ModelLoadError) as exc:
            logger.warning("Drift monitoring unavailable: %s", exc)
        try:
            state.slow_threshold_hours = float(
                load_json(metrics_path)["slow_threshold_hours"]
            )
        except (ModelNotFoundError, ModelLoadError, KeyError):
            pass  # keep the default from config
        app.state.service = state
        yield

    app = FastAPI(
        title="NYC 311 Resolution Predictor",
        description="Predicts whether a 311 service request will be slow to resolve.",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def add_timing_header(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Process-Time-ms"] = f"{(time.perf_counter() - start) * 1000:.2f}"
        return response

    @app.get("/health", response_model=HealthResponse, tags=["monitoring"])
    def health(response: Response):
        """Is the service up, is the model loaded, and how fast are predictions?"""
        state: ServiceState = app.state.service
        latencies = list(state.latencies_ms)
        if state.model is None:
            response.status_code = 503  # tells load balancers not to send traffic here
        return HealthResponse(
            status="ok" if state.model is not None else "degraded",
            model_loaded=state.model is not None,
            uptime_seconds=round(time.monotonic() - state.started_monotonic, 2),
            started_at=state.started_at,
            total_predictions=state.total_predictions,
            avg_latency_ms=round(sum(latencies) / len(latencies), 3) if latencies else None,
            p95_latency_ms=round(_percentile(latencies, 0.95), 3) if latencies else None,
        )

    @app.post("/predict", response_model=PredictionResponse, tags=["inference"])
    def predict(request: PredictionRequest):
        """Probability that this request will take longer than the slow threshold."""
        state: ServiceState = app.state.service
        if state.model is None:
            raise HTTPException(status_code=503, detail="Model is not loaded. Train a model first.")

        start = time.perf_counter()
        row = request.to_feature_row()
        features = pd.DataFrame([row], columns=config.FEATURE_COLUMNS)
        probability = float(state.model.predict_proba(features)[0, 1])
        latency_ms = (time.perf_counter() - start) * 1000

        state.record(row, latency_ms)
        return PredictionResponse(
            slow_probability=round(probability, 4),
            is_slow=probability >= 0.5,
            slow_threshold_hours=state.slow_threshold_hours,
        )

    @app.get("/drift", response_model=DriftResponse, tags=["monitoring"])
    def drift():
        """Compare recent requests with the training data (PSI per feature)."""
        state: ServiceState = app.state.service
        if state.reference_stats is None:
            raise HTTPException(status_code=503, detail="No training summary available.")

        recent = list(state.recent_inputs)
        if len(recent) < config.DRIFT_MIN_ROWS:
            return DriftResponse(
                status="insufficient_data",
                n_rows=len(recent),
                min_rows_required=config.DRIFT_MIN_ROWS,
                threshold=config.DRIFT_PSI_THRESHOLD,
                features={},
                drifted_features=[],
            )

        report = check_drift(state.reference_stats, pd.DataFrame(recent))

        # Save the check, but at most once a minute so the history file stays readable.
        now = time.monotonic()
        with state.lock:
            due = (
                state.last_drift_record is None
                or now - state.last_drift_record >= config.DRIFT_RECORD_MIN_SECONDS
            )
            if due:
                state.last_drift_record = now
        if due:
            record_drift_check(report, history_path, alerts_path, source="api")

        return DriftResponse(
            status="drift_detected" if report["drift_detected"] else "ok",
            min_rows_required=config.DRIFT_MIN_ROWS,
            **report,
        )

    @app.get("/drift/history", response_model=DriftHistoryResponse, tags=["monitoring"])
    def drift_history(limit: int = Query(20, ge=1, le=200)):
        """The most recent saved drift checks, newest first."""
        return DriftHistoryResponse(records=read_history(history_path, limit))

    # ---- model versions: read-only view, and key-protected actions ----------------------

    models_dir = model_path.parent

    def require_admin(x_admin_key: str | None = Header(default=None)) -> None:
        try:
            admin.require_admin(x_admin_key)
        except admin.AdminError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    def swap_in(loaded: dict) -> None:
        """Start serving a newly loaded model. Predictions in flight finish first."""
        state: ServiceState = app.state.service
        with state.lock:
            state.model = loaded["model"]
            state.reference_stats = loaded["reference_stats"]
            state.slow_threshold_hours = loaded["slow_threshold_hours"]

    @app.get("/registry", tags=["registry"])
    def registry_view(limit: int = Query(20, ge=1, le=200)):
        """Which model version is live, all versions, and recent promotions/rollbacks."""
        return admin.registry_overview(models_dir, limit)

    @app.post("/admin/rollback", tags=["admin"], dependencies=[Depends(require_admin)])
    def admin_rollback(reason: str = Query("rollback via API", max_length=200)):
        """Go back to the previous model version and start serving it. Needs X-Admin-Key."""
        try:
            result, loaded = admin.rollback_live(
                models_dir, model_path, reference_path, metrics_path, reason
            )
        except admin.AdminError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
        swap_in(loaded)
        return result

    @app.post("/admin/reload", tags=["admin"], dependencies=[Depends(require_admin)])
    def admin_reload():
        """Load the model files now on disk (after a promotion). Needs X-Admin-Key."""
        try:
            result, loaded = admin.reload_live(
                models_dir, model_path, reference_path, metrics_path
            )
        except admin.AdminError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
        swap_in(loaded)
        return result

    return app


app = create_app()
