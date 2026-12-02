"""The API's admin endpoints and its behaviour when files are missing or damaged."""

import pytest

from mlops_engine import config, registry
from mlops_engine.data import clean_and_label, make_synthetic
from mlops_engine.train import run_training

pytest.importorskip("fastapi")

WEAK = {"max_iter": 1, "max_leaf_nodes": 2, "learning_rate": 0.01}
KEY = "test-admin-key"


def _client_for(models_dir):
    from fastapi.testclient import TestClient

    from mlops_engine.api.main import create_app

    app = create_app(
        model_path=models_dir / "model.joblib",
        reference_path=models_dir / "reference_stats.json",
    )
    return TestClient(app)


@pytest.fixture
def versioned_client(tmp_path, monkeypatch):
    """An API whose live model is v0002; v0001 is saved so a rollback is possible."""
    monkeypatch.setenv(config.ADMIN_KEY_ENV, KEY)
    run_training(synthetic=True, params=WEAK, models_dir=tmp_path, log_to_mlflow=False)
    registry.init(tmp_path)
    newer = clean_and_label(make_synthetic(start="2025-03-15", seed=2))
    assert registry.challenge(newer, tmp_path)["decision"] == "promoted"
    with _client_for(tmp_path) as client:
        yield client, tmp_path


# ---- the key ---------------------------------------------------------------


def test_rollback_without_a_key_is_401(versioned_client):
    client, _ = versioned_client
    assert client.post("/admin/rollback").status_code == 401


def test_rollback_with_the_wrong_key_is_401_and_changes_nothing(versioned_client):
    client, models_dir = versioned_client
    response = client.post("/admin/rollback", headers={"X-Admin-Key": "nope"})
    assert response.status_code == 401
    assert registry.status(models_dir)["champion"] == "v0002"


def test_reload_without_a_key_is_401(versioned_client):
    client, _ = versioned_client
    assert client.post("/admin/reload").status_code == 401


def test_admin_is_switched_off_when_no_key_is_configured(versioned_client, monkeypatch):
    client, _ = versioned_client
    monkeypatch.delenv(config.ADMIN_KEY_ENV)
    response = client.post("/admin/rollback", headers={"X-Admin-Key": KEY})
    assert response.status_code == 503


def test_reading_the_registry_needs_no_key(versioned_client):
    client, _ = versioned_client
    body = client.get("/registry").json()
    assert body["champion"] == "v0002"


# ---- rollback through the API ------------------------------------------------


def test_rollback_with_the_key_switches_the_live_model(versioned_client, valid_payload):
    client, models_dir = versioned_client
    response = client.post(
        "/admin/rollback?reason=checking", headers={"X-Admin-Key": KEY}
    )
    assert response.status_code == 200
    assert response.json()["champion"] == "v0001"
    assert client.get("/registry").json()["champion"] == "v0001"
    assert client.post("/predict", json=valid_payload).status_code == 200  # still serving
    assert registry.read_audit(models_dir, 1)[0]["reason"] == "API: checking"


def test_second_rollback_has_nothing_to_go_back_to(versioned_client):
    client, _ = versioned_client
    headers = {"X-Admin-Key": KEY}
    assert client.post("/admin/rollback", headers=headers).status_code == 200
    assert client.post("/admin/rollback", headers=headers).status_code == 409


def test_reload_with_a_damaged_file_keeps_serving_the_old_model(versioned_client, valid_payload):
    client, models_dir = versioned_client
    (models_dir / "model.joblib").write_bytes(b"garbage")
    response = client.post("/admin/reload", headers={"X-Admin-Key": KEY})
    assert response.status_code == 500
    assert client.get("/health").status_code == 200
    assert client.post("/predict", json=valid_payload).status_code == 200


# ---- failure behaviour: bad files at start-up ---------------------------------


def test_damaged_model_file_means_503_not_a_crash(artifact_dir, valid_payload):
    (artifact_dir / "model.joblib").write_bytes(b"this is not a model")
    with _client_for(artifact_dir) as client:
        assert client.get("/health").status_code == 503
        assert client.post("/predict", json=valid_payload).status_code == 503


def test_damaged_reference_file_only_switches_off_drift(artifact_dir, valid_payload):
    (artifact_dir / "reference_stats.json").write_text("{broken", encoding="utf-8")
    with _client_for(artifact_dir) as client:
        assert client.post("/predict", json=valid_payload).status_code == 200
        assert client.get("/drift").status_code == 503


def test_registry_view_works_before_any_registry_exists(artifact_dir):
    with _client_for(artifact_dir) as client:
        body = client.get("/registry").json()
        assert body["initialised"] is False


def test_rollback_before_any_registry_exists_is_409(artifact_dir, monkeypatch):
    monkeypatch.setenv(config.ADMIN_KEY_ENV, KEY)
    with _client_for(artifact_dir) as client:
        assert client.post("/admin/rollback", headers={"X-Admin-Key": KEY}).status_code == 409
