"""The admin key rules and the rollback/reload helpers. No web framework needed."""

import pytest

from mlops_engine import admin, config, registry
from mlops_engine.data import clean_and_label, make_synthetic
from mlops_engine.train import run_training

WEAK = {"max_iter": 1, "max_leaf_nodes": 2, "learning_rate": 0.01}


def _paths(models_dir):
    return (
        models_dir,
        models_dir / "model.joblib",
        models_dir / "reference_stats.json",
        models_dir / "metrics.json",
    )


@pytest.fixture
def promoted(tmp_path):
    """A weak v0001 that was replaced by a better v0002 (so a rollback is possible)."""
    run_training(synthetic=True, params=WEAK, models_dir=tmp_path, log_to_mlflow=False)
    registry.init(tmp_path)
    newer = clean_and_label(make_synthetic(start="2025-03-15", seed=2))
    assert registry.challenge(newer, tmp_path)["decision"] == "promoted"
    return tmp_path


# ---- the key ---------------------------------------------------------------


def test_no_key_configured_switches_admin_off():
    with pytest.raises(admin.AdminError) as caught:
        admin.check_admin_key("anything", None)
    assert caught.value.status_code == 503


def test_empty_key_configured_also_switches_admin_off():
    with pytest.raises(admin.AdminError) as caught:
        admin.check_admin_key("", "")
    assert caught.value.status_code == 503


@pytest.mark.parametrize("provided", [None, "", "wrong", "secret ", "SECRET"])
def test_missing_or_wrong_key_is_401(provided):
    with pytest.raises(admin.AdminError) as caught:
        admin.check_admin_key(provided, "secret")
    assert caught.value.status_code == 401


def test_correct_key_is_accepted():
    admin.check_admin_key("secret", "secret")


def test_key_with_unusual_characters_does_not_crash():
    admin.check_admin_key("pässwörd-🔑", "pässwörd-🔑")
    with pytest.raises(admin.AdminError):
        admin.check_admin_key("pässwörd", "pässwörd-🔑")


def test_key_is_read_from_the_environment(monkeypatch):
    monkeypatch.delenv(config.ADMIN_KEY_ENV, raising=False)
    with pytest.raises(admin.AdminError) as caught:
        admin.require_admin("x")
    assert caught.value.status_code == 503
    monkeypatch.setenv(config.ADMIN_KEY_ENV, "k")
    admin.require_admin("k")
    with pytest.raises(admin.AdminError):
        admin.require_admin("not-k")


# ---- rollback and reload -----------------------------------------------------


def test_rollback_live_restores_v0001_and_returns_a_loadable_model(promoted):
    result, loaded = admin.rollback_live(*_paths(promoted), reason="bad results")
    assert result["champion"] == "v0001"
    assert hasattr(loaded["model"], "predict_proba")
    assert loaded["slow_threshold_hours"] > 0
    latest = registry.read_audit(promoted, 1)[0]
    assert latest["event"] == "rolled_back" and latest["reason"] == "API: bad results"


def test_rollback_with_nothing_earlier_is_409_and_changes_nothing(tmp_path):
    run_training(synthetic=True, models_dir=tmp_path, log_to_mlflow=False)
    registry.init(tmp_path)
    before = (tmp_path / "model.joblib").read_bytes()
    with pytest.raises(admin.AdminError) as caught:
        admin.rollback_live(*_paths(tmp_path), reason="x")
    assert caught.value.status_code == 409
    assert (tmp_path / "model.joblib").read_bytes() == before


def test_rollback_without_a_registry_is_409(tmp_path):
    with pytest.raises(admin.AdminError) as caught:
        admin.rollback_live(*_paths(tmp_path), reason="x")
    assert caught.value.status_code == 409


def test_reload_returns_the_champion_and_is_logged(promoted):
    result, loaded = admin.reload_live(*_paths(promoted))
    assert result == {"reloaded": True, "champion": "v0002"}
    assert hasattr(loaded["model"], "predict_proba")
    assert registry.read_audit(promoted, 1)[0]["event"] == "reloaded"


def test_reload_with_a_damaged_model_file_is_a_clean_500(promoted):
    (promoted / "model.joblib").write_bytes(b"this is not a model")
    with pytest.raises(admin.AdminError) as caught:
        admin.reload_live(*_paths(promoted))
    assert caught.value.status_code == 500
    assert "NOT changed" in caught.value.detail


def test_reload_with_a_missing_model_file_is_a_clean_500(promoted):
    (promoted / "model.joblib").unlink()
    with pytest.raises(admin.AdminError) as caught:
        admin.reload_live(*_paths(promoted))
    assert caught.value.status_code == 500


def test_reload_with_a_metrics_file_missing_the_threshold_is_a_clean_500(promoted):
    (promoted / "metrics.json").write_text("{}", encoding="utf-8")
    with pytest.raises(admin.AdminError) as caught:
        admin.reload_live(*_paths(promoted))
    assert caught.value.status_code == 500


# ---- read-only overview ------------------------------------------------------


def test_overview_before_any_registry_says_so(tmp_path):
    overview = admin.registry_overview(tmp_path)
    assert overview["initialised"] is False and overview["recent_events"] == []


def test_overview_shows_champion_versions_and_events(promoted):
    overview = admin.registry_overview(promoted)
    assert overview["initialised"] is True
    assert overview["champion"] == "v0002" and overview["previous"] == ["v0001"]
    assert set(overview["versions"]) == {"v0001", "v0002"}
    assert overview["recent_events"][0]["event"] == "promoted"


def test_overview_with_a_damaged_registry_file_does_not_crash(promoted):
    (promoted / "registry" / "registry.json").write_text("{broken", encoding="utf-8")
    overview = admin.registry_overview(promoted)
    assert overview["initialised"] is False and "damaged" in overview["problem"]
