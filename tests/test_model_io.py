import pytest

from mlops_engine import config
from mlops_engine.model_io import (
    ModelLoadError,
    ModelNotFoundError,
    load_json,
    load_model,
    save_model,
)


def test_missing_model_gives_a_helpful_error(tmp_path):
    with pytest.raises(ModelNotFoundError, match="Train one first"):
        load_model(tmp_path / "nope.joblib")


def test_missing_model_error_is_a_file_not_found_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "nope.joblib")


def test_saved_model_gives_identical_predictions(tmp_path, trained, synthetic_df):
    path = save_model(trained.pipeline, tmp_path / "model.joblib")
    reloaded = load_model(path)
    sample = synthetic_df[config.FEATURE_COLUMNS].head(20)
    assert (reloaded.predict_proba(sample) == trained.pipeline.predict_proba(sample)).all()


def test_corrupt_model_file_is_reported(tmp_path):
    bad = tmp_path / "model.joblib"
    bad.write_text("this is not a model")
    with pytest.raises(ModelLoadError):
        load_model(bad)


def test_corrupt_json_is_reported(tmp_path):
    bad = tmp_path / "stats.json"
    bad.write_text("{not json")
    with pytest.raises(ModelLoadError):
        load_json(bad)
