"""Drift history and alerts: two small append-only files that live next to the model.

drift_history.jsonl  one JSON object per drift check (what was checked, PSI per feature)
alerts.log           one readable line each time a check finds drift

A failure to write these files must never break predictions or the drift endpoint,
so write errors are logged and swallowed.
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger("mlops_engine.monitoring")


def record_drift_check(
    report: dict, history_path: Path, alerts_path: Path, source: str
) -> dict:
    """Save one drift report to the history and, if drift was found, write an alert line."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    record = {
        "checked_at": now,
        "source": source,
        "n_rows": report["n_rows"],
        "threshold": report["threshold"],
        "drift_detected": report["drift_detected"],
        "drifted_features": report["drifted_features"],
        "psi": {name: info["psi"] for name, info in report["features"].items()},
    }
    try:
        history_path.parent.mkdir(parents=True, exist_ok=True)
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        if report["drift_detected"]:
            details = ", ".join(
                f"{name} (PSI {report['features'][name]['psi']})"
                for name in report["drifted_features"]
            )
            line = f"{now} ALERT drift detected in {details}; {report['n_rows']} rows, {source}"
            with alerts_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
            logger.warning(line)
    except OSError as exc:
        logger.warning("Could not write drift history or alert: %s", exc)
    return record


def read_history(history_path: Path, limit: int = 20) -> list[dict]:
    """The most recent drift checks, newest first. Damaged lines are skipped."""
    try:
        lines = history_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    records = []
    for line in reversed(lines):
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
        if len(records) >= limit:
            break
    return records
