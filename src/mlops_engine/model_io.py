"""Saving and loading the trained model (and its small JSON companions).

Security note: joblib files are Python pickles, and loading one can run code.
Only ever load model files that you trained yourself.
"""

import json
from pathlib import Path

import joblib

from mlops_engine import config


class ModelNotFoundError(FileNotFoundError):
    """Raised when the model (or a companion file) has not been created yet."""


class ModelLoadError(RuntimeError):
    """Raised when a file exists but cannot be read (corrupt or incompatible)."""


def save_model(model, path: Path = config.MODEL_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def load_model(path: Path = config.MODEL_PATH):
    path = Path(path)
    if not path.exists():
        raise ModelNotFoundError(
            f"No trained model at {path}. Train one first: python -m mlops_engine.train"
        )
    try:
        return joblib.load(path)
    except Exception as exc:  # pickle can fail in many ways; wrap them all
        raise ModelLoadError(f"Could not load model from {path}: {exc}") from exc


def save_json(data: dict, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))
    return path


def load_json(path: Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise ModelNotFoundError(f"File not found: {path}. Train a model first.")
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ModelLoadError(f"Could not parse {path}: {exc}") from exc
