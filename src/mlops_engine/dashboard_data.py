"""Everything the dashboard shows, prepared as plain Python.

The Streamlit page (dashboard/app.py) only draws what these functions return, so the
logic here is tested without Streamlit. The dashboard is READ-ONLY: it only sends GET
requests to the API and has no buttons that change anything.

One detail: asking the API for /drift makes the API save a drift record (at most one a
minute), exactly as if you had called /drift yourself.
"""

import json
import urllib.error
import urllib.request
from collections.abc import Callable

DEFAULT_API_URL = "http://127.0.0.1:8001"


def fetch_json(base_url: str, path: str, timeout: float = 3.0) -> tuple[dict | None, str | None]:
    """GET one API page. Returns (data, None) or (None, plain-words reason it failed)."""
    url = base_url.rstrip("/") + path
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return json.load(response), None
    except urllib.error.HTTPError as exc:  # the API answered, but with an error status
        try:
            body = json.load(exc)
        except (ValueError, OSError):
            body = None
        # /health answers 503 with a useful JSON body when no model is loaded.
        if isinstance(body, dict) and "status" in body:
            return body, None
        detail = body.get("detail") if isinstance(body, dict) else None
        return None, f"HTTP {exc.code}" + (f": {detail}" if detail else "")
    except ValueError:
        return None, "The API answered with something that is not JSON."
    except (urllib.error.URLError, OSError) as exc:  # not running, wrong address, timeout
        return None, f"Cannot reach the API at {base_url} ({exc})"


def load_snapshot(
    base_url: str = DEFAULT_API_URL,
    fetch: Callable[[str, str], tuple[dict | None, str | None]] = fetch_json,
    history_limit: int = 20,
) -> dict:
    """Ask the API for everything the page needs. Never raises; failures go in 'errors'."""
    pages = {
        "health": "/health",
        "registry": "/registry?limit=10",
        "drift": "/drift",
        "history": f"/drift/history?limit={history_limit}",
    }
    snapshot: dict = {"errors": {}}
    for name, path in pages.items():
        data, error = fetch(base_url, path)
        snapshot[name] = data
        if error:
            snapshot["errors"][name] = error
    return snapshot


def api_is_unreachable(snapshot: dict) -> bool:
    return "Cannot reach" in snapshot["errors"].get("health", "")


# ---- plain-words summaries (level matches Streamlit: success / info / warning / error) ----


def health_summary(health: dict | None) -> tuple[str, str]:
    if health is None:
        return "error", "Health information is not available."
    if not health.get("model_loaded"):
        return "error", "The service is running but NO model is loaded, so it cannot predict."
    return "success", "The service is running and a model is loaded."


def drift_summary(drift: dict | None) -> tuple[str, str]:
    if drift is None:
        return "error", "Drift information is not available (the API may have no training summary)."
    status = drift.get("status")
    if status == "insufficient_data":
        return "info", (
            f"Waiting for traffic: {drift['n_rows']} of {drift['min_rows_required']} recent "
            "requests so far. Drift is not judged on fewer requests than that."
        )
    if status == "drift_detected":
        names = ", ".join(drift.get("drifted_features", []))
        return "warning", (
            f"Drift detected in: {names}. Recent requests look different from the training "
            "data. That does not by itself mean the model got worse."
        )
    return "success", f"No feature is above the drift threshold ({drift['threshold']})."


# ---- tables -------------------------------------------------------------------------------


def psi_rows(drift: dict | None) -> list[dict]:
    """One row per feature, highest PSI first."""
    if not drift or not drift.get("features"):
        return []
    rows = [
        {"feature": name, "psi": info["psi"], "status": "DRIFT" if info["drifted"] else "ok"}
        for name, info in drift["features"].items()
    ]
    return sorted(rows, key=lambda row: row["psi"], reverse=True)


def version_rows(registry: dict | None) -> list[dict]:
    if not registry or not registry.get("initialised"):
        return []
    rows = []
    for version, info in sorted(registry["versions"].items(), reverse=True):
        rows.append(
            {
                "version": version,
                "live": "LIVE" if version == registry["champion"] else "",
                "registered_at": info.get("registered_at", ""),
                "roc_auc (own test rows)": info.get("roc_auc"),
            }
        )
    return rows


def _event_detail(event: dict) -> str:
    kind = event.get("event")
    if kind == "promoted":
        return (
            f"{event.get('from')} -> {event.get('to')}: ROC-AUC {event.get('champion_roc_auc')}"
            f" -> {event.get('challenger_roc_auc')} on {event.get('comparison_rows')} rows "
            f"(required gain {event.get('required_gain')})"
        )
    if kind == "rolled_back":
        return f"{event.get('from')} -> {event.get('to')} ({event.get('reason')})"
    if kind == "registered":
        return f"{event.get('version')} ({event.get('reason')})"
    if kind == "rejected":
        return str(event.get("reason", ""))
    if kind == "reloaded":
        return f"champion {event.get('champion')} (by {event.get('by')})"
    others = {k: v for k, v in event.items() if k not in ("time", "event")}
    return ", ".join(f"{k}={v}" for k, v in others.items())


def event_rows(registry: dict | None) -> list[dict]:
    if not registry:
        return []
    return [
        {
            "time": event.get("time", ""),
            "event": event.get("event", ""),
            "detail": _event_detail(event),
        }
        for event in registry.get("recent_events", [])
    ]


def history_rows(history: dict | None) -> list[dict]:
    if not history:
        return []
    rows = []
    for record in history.get("records", []):
        psi = record.get("psi") or {}
        rows.append(
            {
                "checked_at": record.get("checked_at", ""),
                "source": record.get("source", ""),
                "rows": record.get("n_rows"),
                "drift": "yes" if record.get("drift_detected") else "no",
                "drifted_features": ", ".join(record.get("drifted_features", [])),
                "highest_psi": max(psi.values()) if psi else None,
            }
        )
    return rows
