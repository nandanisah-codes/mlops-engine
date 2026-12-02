"""End-to-end tests of the web API, using a real (tiny) trained model."""

import pytest

from mlops_engine import config

pytest.importorskip("fastapi")


def test_health_reports_ok_with_a_model(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["uptime_seconds"] >= 0


def test_health_is_503_without_a_model(empty_client):
    response = empty_client.get("/health")
    assert response.status_code == 503
    assert response.json()["status"] == "degraded"
    assert response.json()["model_loaded"] is False


def test_predict_returns_a_probability(client, valid_payload):
    response = client.post("/predict", json=valid_payload)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["slow_probability"] <= 1.0
    assert isinstance(body["is_slow"], bool)
    assert body["slow_threshold_hours"] > 0


def test_responses_carry_a_timing_header(client, valid_payload):
    response = client.post("/predict", json=valid_payload)
    assert float(response.headers["X-Process-Time-ms"]) >= 0


def test_predict_accepts_unseen_complaint_types(client, valid_payload):
    valid_payload["complaint_type"] = "BRAND NEW COMPLAINT TYPE"
    assert client.post("/predict", json=valid_payload).status_code == 200


@pytest.mark.parametrize(
    "field, bad_value",
    [("borough", "ATLANTIS"), ("open_data_channel_type", "FAX"), ("created_at", "yesterday-ish")],
)
def test_invalid_input_gets_422(client, valid_payload, field, bad_value):
    valid_payload[field] = bad_value
    assert client.post("/predict", json=valid_payload).status_code == 422


def test_missing_field_gets_422(client, valid_payload):
    del valid_payload["agency"]
    assert client.post("/predict", json=valid_payload).status_code == 422


def test_predict_is_503_without_a_model(empty_client, valid_payload):
    assert empty_client.post("/predict", json=valid_payload).status_code == 503


def test_health_counts_predictions_and_latency(client, valid_payload):
    for _ in range(3):
        client.post("/predict", json=valid_payload)
    body = client.get("/health").json()
    assert body["total_predictions"] == 3
    assert body["avg_latency_ms"] is not None
    assert body["p95_latency_ms"] >= 0


def test_drift_needs_enough_data_first(client, valid_payload):
    client.post("/predict", json=valid_payload)
    body = client.get("/drift").json()
    assert body["status"] == "insufficient_data"
    assert body["n_rows"] == 1


def test_drift_flags_a_very_different_traffic_pattern(client, valid_payload):
    # Identical requests (just over the minimum window) look nothing like the training mix.
    for _ in range(config.DRIFT_MIN_ROWS + 20):
        client.post("/predict", json=valid_payload)
    body = client.get("/drift").json()
    assert body["status"] == "drift_detected"
    assert "complaint_type" in body["drifted_features"]


def test_drift_is_503_without_a_reference(empty_client):
    assert empty_client.get("/drift").status_code == 503
