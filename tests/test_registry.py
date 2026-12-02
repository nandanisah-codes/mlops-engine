"""Promotion gate, rollback and audit log. All on synthetic data, no network."""

import json

import pytest

from mlops_engine import registry
from mlops_engine.data import clean_and_label, make_synthetic
from mlops_engine.train import run_training

WEAK = {"max_iter": 1, "max_leaf_nodes": 2, "learning_rate": 0.01}  # a deliberately poor model


def _newer_data(seed=2):
    """Fake requests from AFTER the champion's training window."""
    return clean_and_label(make_synthetic(start="2025-03-15", seed=seed))


@pytest.fixture
def weak_champion(tmp_path):
    """A live (but poor) model registered as v0001."""
    run_training(synthetic=True, params=WEAK, models_dir=tmp_path, log_to_mlflow=False)
    registry.init(tmp_path)
    return tmp_path


@pytest.fixture
def strong_champion(tmp_path):
    run_training(synthetic=True, models_dir=tmp_path, log_to_mlflow=False)
    registry.init(tmp_path)
    return tmp_path


def _events(models_dir):
    return [e["event"] for e in registry.read_audit(models_dir, 50)]


def test_init_makes_v0001_the_champion_and_logs_it(strong_champion):
    state = registry.status(strong_champion)
    assert state["champion"] == "v0001" and state["previous"] == []
    assert _events(strong_champion) == ["registered"]


def test_init_twice_is_refused(strong_champion):
    with pytest.raises(registry.RegistryError):
        registry.init(strong_champion)


def test_init_without_a_trained_model_is_refused(tmp_path):
    with pytest.raises(registry.RegistryError):
        registry.init(tmp_path)


def test_actions_need_a_registry(tmp_path):
    with pytest.raises(registry.RegistryError):
        registry.status(tmp_path)
    with pytest.raises(registry.RegistryError):
        registry.rollback(tmp_path)


def test_better_challenger_is_promoted_and_goes_live(weak_champion):
    outcome = registry.challenge(_newer_data(), weak_champion)
    assert outcome["decision"] == "promoted" and outcome["new_champion"] == "v0002"
    state = registry.status(weak_champion)
    assert state["champion"] == "v0002" and state["previous"] == ["v0001"]
    live = json.loads((weak_champion / "metrics.json").read_text())
    assert live["comparison"]["challenger_roc_auc"] == outcome["challenger_roc_auc"]
    assert _events(weak_champion) == ["promoted", "registered"]


def test_worse_challenger_is_rejected_and_live_model_is_untouched(strong_champion):
    before = (strong_champion / "model.joblib").read_bytes()
    outcome = registry.challenge(_newer_data(), strong_champion, params=WEAK)
    assert outcome["decision"] == "rejected" and "below the required" in outcome["reason"]
    assert registry.status(strong_champion)["champion"] == "v0001"
    assert (strong_champion / "model.joblib").read_bytes() == before
    assert _events(strong_champion)[0] == "rejected"


def test_dry_run_changes_nothing(weak_champion):
    outcome = registry.challenge(_newer_data(), weak_champion, dry_run=True)
    assert outcome["decision"] == "would_promote"
    assert registry.status(weak_champion)["champion"] == "v0001"
    assert _events(weak_champion) == ["registered"]


def test_too_little_newer_data_means_no_promotion(weak_champion):
    outcome = registry.challenge(_newer_data(), weak_champion, min_rows=10**9)
    assert outcome["decision"] == "rejected" and "comparison rows" in outcome["reason"]
    assert registry.status(weak_champion)["champion"] == "v0001"


def test_challenger_that_cannot_be_trained_is_rejected_and_logged(strong_champion):
    one_class = _newer_data()
    one_class["is_slow"] = 0
    outcome = registry.challenge(one_class, strong_champion)
    assert outcome["decision"] == "rejected" and "could not be trained" in outcome["reason"]
    assert _events(strong_champion)[0] == "rejected"


def test_rollback_restores_the_previous_model_and_is_logged(weak_champion):
    original = (weak_champion / "model.joblib").read_bytes()
    registry.challenge(_newer_data(), weak_champion)
    assert (weak_champion / "model.joblib").read_bytes() != original

    result = registry.rollback(weak_champion, reason="test rollback")
    assert result["champion"] == "v0001"
    assert (weak_champion / "model.joblib").read_bytes() == original
    assert registry.status(weak_champion)["champion"] == "v0001"
    latest = registry.read_audit(weak_champion, 1)[0]
    assert latest["event"] == "rolled_back" and latest["reason"] == "test rollback"


def test_rollback_with_nothing_earlier_is_refused(strong_champion):
    with pytest.raises(registry.RegistryError):
        registry.rollback(strong_champion)


def test_rollback_to_a_damaged_version_changes_nothing(weak_champion):
    registry.challenge(_newer_data(), weak_champion)
    live_before = (weak_champion / "model.joblib").read_bytes()
    (weak_champion / "registry" / "versions" / "v0001" / "model.joblib").unlink()
    with pytest.raises(registry.RegistryError):
        registry.rollback(weak_champion)
    assert registry.status(weak_champion)["champion"] == "v0002"
    assert (weak_champion / "model.joblib").read_bytes() == live_before


def test_audit_log_skips_damaged_lines(strong_champion):
    log = strong_champion / "audit_log.jsonl"
    log.write_text(log.read_text() + "not json at all\n", encoding="utf-8")
    assert [e["event"] for e in registry.read_audit(strong_champion)] == ["registered"]
