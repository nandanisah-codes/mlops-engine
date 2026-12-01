import pytest

from mlops_engine import config
from mlops_engine.data import clean_and_label, make_synthetic
from mlops_engine.model_io import load_json, load_model
from mlops_engine.train import run_training, train_model


def test_model_beats_the_naive_baseline(trained):
    metrics = trained.metrics
    assert metrics["model"]["roc_auc"] > 0.6
    assert metrics["model"]["f1"] > metrics["baseline"]["f1"]


def test_metrics_are_complete_and_sensible(trained):
    for name in ("model", "baseline"):
        for key in ("accuracy", "precision", "recall", "f1"):
            assert 0.0 <= trained.metrics[name][key] <= 1.0
    assert trained.metrics["n_train"] > trained.metrics["n_test"] > 0


def test_pipeline_predicts_probabilities(trained, synthetic_df):
    sample = synthetic_df[config.FEATURE_COLUMNS].head(5)
    probabilities = trained.pipeline.predict_proba(sample)[:, 1]
    assert ((probabilities >= 0) & (probabilities <= 1)).all()


def test_unseen_category_does_not_crash(trained, synthetic_df):
    sample = synthetic_df[config.FEATURE_COLUMNS].head(1).copy()
    sample["complaint_type"] = "A COMPLAINT TYPE NEVER SEEN IN TRAINING"
    assert trained.pipeline.predict_proba(sample).shape == (1, 2)


def test_run_training_saves_all_artifacts(tmp_path):
    run_training(synthetic=True, models_dir=tmp_path, log_to_mlflow=False)
    assert load_model(tmp_path / "model.joblib") is not None
    summary = load_json(tmp_path / "metrics.json")
    assert summary["slow_threshold_hours"] == config.SLOW_THRESHOLD_HOURS
    assert "model" in summary and "baseline" in summary
    assert "features" in load_json(tmp_path / "reference_stats.json")


def test_single_class_data_is_rejected():
    df = clean_and_label(make_synthetic(), slow_threshold_hours=100_000)  # nothing is "slow"
    with pytest.raises(ValueError, match="only one class"):
        train_model(df)
