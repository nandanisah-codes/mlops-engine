"""Shared test fixtures. Every test runs on synthetic data, so no network is needed."""

import pytest

from mlops_engine import config
from mlops_engine.data import load_training_data
from mlops_engine.model_io import save_json, save_model
from mlops_engine.train import train_model


@pytest.fixture(scope="session")
def synthetic_df():
    """Cleaned, labelled fake data (built once per test session)."""
    return load_training_data(synthetic=True)


@pytest.fixture(scope="session")
def trained(synthetic_df):
    """A model trained once on the fake data and reused by many tests."""
    return train_model(synthetic_df)


@pytest.fixture
def artifact_dir(tmp_path, trained):
    """A temporary models folder holding a saved model and its drift reference."""
    save_model(trained.pipeline, tmp_path / "model.joblib")
    save_json(trained.reference_stats, tmp_path / "reference_stats.json")
    save_json({"slow_threshold_hours": config.SLOW_THRESHOLD_HOURS}, tmp_path / "metrics.json")
    return tmp_path


@pytest.fixture
def client(artifact_dir):
    """A test client for an API that has a model loaded."""
    from fastapi.testclient import TestClient

    from mlops_engine.api.main import create_app

    app = create_app(
        model_path=artifact_dir / "model.joblib",
        reference_path=artifact_dir / "reference_stats.json",
    )
    with TestClient(app) as test_client:  # "with" runs the startup code that loads the model
        yield test_client


@pytest.fixture
def empty_client(tmp_path):
    """A test client for an API started with NO model, to test failure behaviour."""
    from fastapi.testclient import TestClient

    from mlops_engine.api.main import create_app

    app = create_app(
        model_path=tmp_path / "missing.joblib",
        reference_path=tmp_path / "missing.json",
    )
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def valid_payload():
    """A request body the API should accept."""
    return {
        "agency": "HPD",
        "complaint_type": "HEAT/HOT WATER",
        "borough": "BROOKLYN",
        "open_data_channel_type": "ONLINE",
        "created_at": "2025-03-04T14:30:00",
    }
