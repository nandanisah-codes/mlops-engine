"""The API saves drift checks (at most one a minute) and serves them back."""

import pytest

from mlops_engine import config

pytest.importorskip("fastapi")


def _send_drifting_traffic(client, payload):
    for _ in range(config.DRIFT_MIN_ROWS + 20):
        client.post("/predict", json=payload)


def test_history_is_empty_before_any_check(client):
    assert client.get("/drift/history").json() == {"records": []}


def test_drift_check_is_saved_and_raises_an_alert(client, valid_payload, artifact_dir):
    _send_drifting_traffic(client, valid_payload)
    assert client.get("/drift").json()["status"] == "drift_detected"
    records = client.get("/drift/history").json()["records"]
    assert len(records) == 1 and records[0]["source"] == "api"
    assert "ALERT" in (artifact_dir / "alerts.log").read_text(encoding="utf-8")


def test_repeated_checks_within_a_minute_are_saved_once(client, valid_payload):
    _send_drifting_traffic(client, valid_payload)
    for _ in range(3):
        client.get("/drift")
    assert len(client.get("/drift/history").json()["records"]) == 1


def test_history_limit_is_validated(client):
    assert client.get("/drift/history?limit=0").status_code == 422
