"""Drift history and alerts: written when they should be, and never able to break the service."""

import json

from mlops_engine.monitoring import read_history, record_drift_check


def _report(drift: bool) -> dict:
    return {
        "n_rows": 600,
        "threshold": 0.2,
        "drift_detected": drift,
        "drifted_features": ["complaint_type"] if drift else [],
        "features": {
            "complaint_type": {"psi": 0.72 if drift else 0.03, "drifted": drift},
            "borough": {"psi": 0.01, "drifted": False},
        },
    }


def test_clean_check_is_recorded_without_an_alert(tmp_path):
    history, alerts = tmp_path / "h.jsonl", tmp_path / "a.log"
    record_drift_check(_report(False), history, alerts, source="test")
    assert len(read_history(history)) == 1
    assert not alerts.exists()


def test_drift_writes_an_alert_line(tmp_path):
    history, alerts = tmp_path / "h.jsonl", tmp_path / "a.log"
    record_drift_check(_report(True), history, alerts, source="test")
    text = alerts.read_text(encoding="utf-8")
    assert "ALERT" in text and "complaint_type" in text and "0.72" in text


def test_history_is_newest_first_and_respects_the_limit(tmp_path):
    history, alerts = tmp_path / "h.jsonl", tmp_path / "a.log"
    for source in ("one", "two", "three"):
        record_drift_check(_report(False), history, alerts, source=source)
    assert [r["source"] for r in read_history(history, limit=2)] == ["three", "two"]


def test_damaged_history_lines_are_skipped(tmp_path):
    history = tmp_path / "h.jsonl"
    history.write_text('{"source": "good"}\nthis is not json\n', encoding="utf-8")
    assert read_history(history) == [{"source": "good"}]


def test_missing_history_file_gives_an_empty_list(tmp_path):
    assert read_history(tmp_path / "nothing.jsonl") == []


def test_unwritable_location_does_not_raise(tmp_path):
    blocked = tmp_path / "blocked"
    blocked.mkdir()  # a folder where a file is expected, so opening it for writing fails
    record = record_drift_check(_report(True), blocked, tmp_path / "a.log", source="test")
    assert record["drift_detected"] is True
    json.dumps(record)  # the record is still returned and valid
