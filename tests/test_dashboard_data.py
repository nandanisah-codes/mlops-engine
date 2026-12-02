"""What the dashboard shows. Uses a tiny local web server, so no Streamlit or FastAPI needed."""

import importlib.util
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pandas as pd
import pytest

from mlops_engine import dashboard_data as dd
from mlops_engine.data import clean_and_label, make_synthetic

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "replay_traffic.py"
_spec = importlib.util.spec_from_file_location("replay_traffic", _SCRIPT)
replay = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(replay)


@pytest.fixture
def fake_api():
    """A local server answering a few fixed pages. Yields its base URL."""
    pages = {
        "/ok": (200, b'{"status": "ok"}'),
        "/degraded": (503, b'{"status": "degraded", "model_loaded": false}'),
        "/nodrift": (503, b'{"detail": "No training summary available."}'),
        "/notjson": (200, b"<html>hello</html>"),
        "/errorbody": (500, b"oops"),
    }

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            status, body = pages.get(self.path, (404, b'{"detail": "Not Found"}'))
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


# ---- fetching --------------------------------------------------------------------------


def test_fetch_returns_the_json(fake_api):
    assert dd.fetch_json(fake_api, "/ok") == ({"status": "ok"}, None)


def test_fetch_keeps_the_body_of_a_503_health_answer(fake_api):
    data, error = dd.fetch_json(fake_api, "/degraded")
    assert error is None and data["status"] == "degraded"


def test_fetch_reports_the_detail_of_an_error_answer(fake_api):
    data, error = dd.fetch_json(fake_api, "/nodrift")
    assert data is None and "No training summary" in error and "503" in error


def test_fetch_reports_a_404(fake_api):
    data, error = dd.fetch_json(fake_api, "/missing")
    assert data is None and "404" in error


def test_fetch_survives_an_error_page_that_is_not_json(fake_api):
    data, error = dd.fetch_json(fake_api, "/errorbody")
    assert data is None and "500" in error


def test_fetch_survives_a_200_answer_that_is_not_json(fake_api):
    data, error = dd.fetch_json(fake_api, "/notjson")
    assert data is None and "not JSON" in error


def test_fetch_says_so_when_nothing_is_listening():
    data, error = dd.fetch_json("http://127.0.0.1:1", "/health", timeout=1)
    assert data is None and "Cannot reach" in error


# ---- the snapshot ----------------------------------------------------------------------


def test_snapshot_collects_every_page_and_records_failures():
    def fetch(base, path):
        if path == "/drift":
            return None, "HTTP 503: No training summary available."
        return {"page": path}, None

    snapshot = dd.load_snapshot("http://x", fetch=fetch)
    assert snapshot["health"] == {"page": "/health"}
    assert snapshot["registry"] == {"page": "/registry?limit=10"}
    assert snapshot["drift"] is None
    assert list(snapshot["errors"]) == ["drift"]
    assert not dd.api_is_unreachable(snapshot)


def test_snapshot_knows_when_the_api_is_not_running():
    snapshot = dd.load_snapshot("http://127.0.0.1:1", fetch=lambda b, p: (None, "Cannot reach x"))
    assert dd.api_is_unreachable(snapshot)


# ---- plain-words summaries -------------------------------------------------------------


def test_health_summary_levels():
    assert dd.health_summary({"model_loaded": True})[0] == "success"
    assert dd.health_summary({"model_loaded": False})[0] == "error"
    assert dd.health_summary(None)[0] == "error"


def test_drift_summary_levels():
    waiting = {"status": "insufficient_data", "n_rows": 12, "min_rows_required": 500}
    level, text = dd.drift_summary(waiting)
    assert level == "info" and "12 of 500" in text
    drifted = {"status": "drift_detected", "drifted_features": ["complaint_type"]}
    level, text = dd.drift_summary(drifted)
    assert level == "warning" and "complaint_type" in text
    assert dd.drift_summary({"status": "ok", "threshold": 0.2})[0] == "success"
    assert dd.drift_summary(None)[0] == "error"


# ---- tables ----------------------------------------------------------------------------


def test_psi_rows_are_sorted_highest_first():
    drift = {"features": {"hour": {"psi": 0.01, "drifted": False},
                          "complaint_type": {"psi": 0.72, "drifted": True}}}
    rows = dd.psi_rows(drift)
    assert [r["feature"] for r in rows] == ["complaint_type", "hour"]
    assert rows[0]["status"] == "DRIFT" and rows[1]["status"] == "ok"
    assert dd.psi_rows({"features": {}}) == [] and dd.psi_rows(None) == []


REGISTRY = {
    "initialised": True,
    "champion": "v0001",
    "versions": {"v0001": {"registered_at": "t1", "roc_auc": 0.954},
                 "v0002": {"registered_at": "t2", "roc_auc": 0.949}},
    "recent_events": [
        {"time": "t3", "event": "rolled_back", "from": "v0002", "to": "v0001", "reason": "test"},
        {"time": "t2", "event": "promoted", "from": "v0001", "to": "v0002",
         "comparison_rows": 89010, "champion_roc_auc": 0.9489,
         "challenger_roc_auc": 0.9494, "required_gain": 0.0},
        {"time": "t0", "event": "something_new", "extra": 1},
    ],
}


def test_version_rows_mark_the_live_model():
    rows = dd.version_rows(REGISTRY)
    assert [r["version"] for r in rows] == ["v0002", "v0001"]
    assert [r["live"] for r in rows] == ["", "LIVE"]
    assert dd.version_rows({"initialised": False}) == [] and dd.version_rows(None) == []


def test_event_rows_describe_each_event_and_survive_unknown_ones():
    rows = dd.event_rows(REGISTRY)
    assert "v0002 -> v0001" in rows[0]["detail"] and "test" in rows[0]["detail"]
    assert "0.9489 -> 0.9494" in rows[1]["detail"] and "89010" in rows[1]["detail"]
    assert rows[2]["detail"] == "extra=1"
    assert dd.event_rows(None) == []


def test_history_rows_summarise_each_check():
    history = {"records": [
        {"checked_at": "t", "source": "api", "n_rows": 520, "drift_detected": True,
         "drifted_features": ["complaint_type"], "psi": {"hour": 0.01, "complaint_type": 0.7}},
        {"checked_at": "t0"},  # a thin or old record must not crash the page
    ]}
    rows = dd.history_rows(history)
    assert rows[0]["drift"] == "yes" and rows[0]["highest_psi"] == 0.7
    assert rows[1]["drift"] == "no" and rows[1]["highest_psi"] is None
    assert dd.history_rows(None) == []


# ---- the traffic replay script -----------------------------------------------------------


def test_replay_payloads_match_what_the_api_accepts():
    pydantic_schemas = pytest.importorskip("mlops_engine.api.schemas")
    df = clean_and_label(make_synthetic(n_rows=50, seed=3))
    payloads = replay.rows_to_payloads(df)
    assert len(payloads) == len(df)
    for payload in payloads:
        pydantic_schemas.PredictionRequest(**payload)  # raises if the API would refuse it
    assert "closed_date" not in payloads[0] and "is_slow" not in payloads[0]


def test_replay_payload_timestamp_is_iso_text():
    df = pd.DataFrame([{"agency": "HPD", "complaint_type": "X", "borough": "BRONX",
                        "open_data_channel_type": "PHONE",
                        "created_date": pd.Timestamp("2026-07-01 13:05:00")}])
    assert replay.rows_to_payloads(df)[0]["created_at"] == "2026-07-01T13:05:00"
