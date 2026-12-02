"""Admin actions for the running service: one shared key, no user accounts.

This file contains no web-framework code on purpose, so every rule here is tested
without starting the API. The API endpoints are thin wrappers around these functions.

The key is read from the ADMIN_API_KEY environment variable. If it is not set, admin
actions are switched off completely (there is no default key to guess).
"""

import hmac
import os
from pathlib import Path

from mlops_engine import config, registry
from mlops_engine.model_io import ModelLoadError, ModelNotFoundError, load_json, load_model


class AdminError(Exception):
    """An admin action was refused or failed. Carries the HTTP status to answer with."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def check_admin_key(provided: str | None, expected: str | None) -> None:
    """Raise AdminError unless `provided` equals the configured key."""
    if not expected:
        raise AdminError(
            503, f"Admin actions are switched off. Set the {config.ADMIN_KEY_ENV} environment "
            "variable and restart the service."
        )
    # compare_digest takes the same time however many characters match, so the key
    # cannot be guessed one character at a time by measuring response times.
    if not provided or not hmac.compare_digest(provided.encode(), expected.encode()):
        raise AdminError(401, "Missing or wrong admin key (send it in the X-Admin-Key header).")


def require_admin(provided: str | None) -> None:
    check_admin_key(provided, os.environ.get(config.ADMIN_KEY_ENV))


def load_live_artifacts(model_path: Path, reference_path: Path, metrics_path: Path) -> dict:
    """Read the live model files. Strict: if anything is wrong, raise and change nothing."""
    try:
        return {
            "model": load_model(model_path),
            "reference_stats": load_json(reference_path),
            "slow_threshold_hours": float(load_json(metrics_path)["slow_threshold_hours"]),
        }
    except (ModelNotFoundError, ModelLoadError, KeyError, ValueError) as exc:
        raise AdminError(
            500, f"The live model files could not be loaded ({exc}). "
            "The running model was NOT changed."
        ) from exc


def _champion(models_dir: Path) -> str | None:
    try:
        return registry.status(models_dir)["champion"]
    except registry.RegistryError:
        return None


def reload_live(models_dir: Path, model_path: Path, reference_path: Path, metrics_path: Path):
    """Load the files now on disk (for example after `registry challenge` promoted a model)."""
    loaded = load_live_artifacts(model_path, reference_path, metrics_path)
    champion = _champion(models_dir)
    registry.audit(models_dir, {"event": "reloaded", "champion": champion, "by": "admin api"})
    return {"reloaded": True, "champion": champion}, loaded


def rollback_live(
    models_dir: Path, model_path: Path, reference_path: Path, metrics_path: Path, reason: str
):
    """Roll the registry back one version, then load the restored files."""
    try:
        result = registry.rollback(models_dir, reason=f"API: {reason}")
    except registry.RegistryError as exc:
        raise AdminError(409, str(exc)) from exc  # nothing was changed
    loaded = load_live_artifacts(model_path, reference_path, metrics_path)
    return result, loaded


def registry_overview(models_dir: Path, limit: int = 20) -> dict:
    """Read-only summary for dashboards: current champion, versions, recent audit events."""
    try:
        state = registry.status(models_dir)
    except registry.RegistryError as exc:
        return {"initialised": False, "problem": str(exc), "recent_events": []}
    return {
        "initialised": True,
        "champion": state["champion"],
        "previous": state["previous"],
        "versions": state["versions"],
        "recent_events": registry.read_audit(models_dir, limit),
    }
