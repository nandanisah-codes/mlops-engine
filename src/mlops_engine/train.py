"""Training pipeline: load data, train, evaluate, log to MLflow, save artifacts.

Run it with:  python -m mlops_engine.train            (real data)
              python -m mlops_engine.train --synthetic (fake data, no download)
"""

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from mlops_engine import config
from mlops_engine.data import load_training_data, time_split
from mlops_engine.drift import compute_reference_stats
from mlops_engine.model_io import save_json, save_model

DEFAULT_PARAMS = {
    "learning_rate": 0.1,
    "max_iter": 200,
    "max_leaf_nodes": 31,
    "l2_regularization": 1.0,
}


@dataclass
class TrainingResult:
    pipeline: Pipeline
    metrics: dict
    reference_stats: dict
    params: dict


def build_pipeline(params: dict | None = None) -> Pipeline:
    """Encoder + gradient boosting model, bundled so they are saved together.

    Categories the model never saw during training become -1, which the model
    treats as "missing", so unseen complaint types cannot crash the API.
    """
    merged = {**DEFAULT_PARAMS, **(params or {})}

    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1,
        encoded_missing_value=-1,
        max_categories=200,  # rare categories are grouped; keeps within the model's limit
    )
    preprocess = ColumnTransformer(
        [
            ("categories", encoder, config.CATEGORICAL_FEATURES),
            ("numbers", "passthrough", config.NUMERIC_FEATURES),
        ]
    )
    is_categorical = [True] * len(config.CATEGORICAL_FEATURES) + [False] * len(
        config.NUMERIC_FEATURES
    )
    model = HistGradientBoostingClassifier(
        categorical_features=is_categorical,
        random_state=config.RANDOM_STATE,
        **merged,
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


def _scores(y_true: pd.Series, y_pred, y_proba) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)) if y_true.nunique() == 2 else None,
    }


def train_model(
    df: pd.DataFrame,
    params: dict | None = None,
    test_fraction: float = config.TEST_FRACTION,
) -> TrainingResult:
    """Train on the past, evaluate on the future, and compare with a naive baseline."""
    train_df, test_df = time_split(df, test_fraction)
    target = config.TARGET_COLUMN
    if train_df[target].nunique() < 2:
        raise ValueError(
            "The training data has only one class. Adjust --slow-hours so that both "
            "fast and slow requests exist."
        )

    x_train, y_train = train_df[config.FEATURE_COLUMNS], train_df[target]
    x_test, y_test = test_df[config.FEATURE_COLUMNS], test_df[target]

    pipeline = build_pipeline(params).fit(x_train, y_train)
    baseline = DummyClassifier(strategy="most_frequent").fit(x_train, y_train)

    metrics = {
        "model": _scores(y_test, pipeline.predict(x_test), pipeline.predict_proba(x_test)[:, 1]),
        "baseline": _scores(
            y_test, baseline.predict(x_test), baseline.predict_proba(x_test)[:, 1]
        ),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "slow_rate_train": float(y_train.mean()),
        "slow_rate_test": float(y_test.mean()),
        "train_window": [str(train_df["created_date"].min()), str(train_df["created_date"].max())],
        "test_window": [str(test_df["created_date"].min()), str(test_df["created_date"].max())],
    }
    return TrainingResult(
        pipeline=pipeline,
        metrics=metrics,
        reference_stats=compute_reference_stats(train_df),
        params={**DEFAULT_PARAMS, **(params or {})},
    )


def _log_to_mlflow(params: dict, metrics: dict, artifacts: list[Path], tags: dict) -> None:
    import mlflow  # imported here so the API image does not need MLflow

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.EXPERIMENT_NAME)
    with mlflow.start_run():
        mlflow.set_tags(tags)
        mlflow.log_params(params)
        mlflow.log_metrics({k: v for k, v in metrics.items() if v is not None})
        for artifact in artifacts:
            mlflow.log_artifact(str(artifact))


def run_training(
    *,
    data_path: Path | None = None,
    synthetic: bool = False,
    slow_threshold_hours: float = config.SLOW_THRESHOLD_HOURS,
    params: dict | None = None,
    models_dir: Path = config.MODELS_DIR,
    log_to_mlflow: bool = True,
) -> TrainingResult:
    """The whole pipeline in one call: data -> train -> save -> track."""
    df = load_training_data(data_path, synthetic, slow_threshold_hours)
    result = train_model(df, params)

    models_dir = Path(models_dir)
    model_path = save_model(result.pipeline, models_dir / "model.joblib")
    reference_path = save_json(result.reference_stats, models_dir / "reference_stats.json")
    summary = {
        **result.metrics,
        "params": result.params,
        "slow_threshold_hours": slow_threshold_hours,
        "data_source": "synthetic" if synthetic else str(data_path or config.TRAIN_DATA_PATH),
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    metrics_path = save_json(summary, models_dir / "metrics.json")

    if log_to_mlflow:
        flat = {f"test_{k}": v for k, v in result.metrics["model"].items()}
        flat |= {f"baseline_{k}": v for k, v in result.metrics["baseline"].items()}
        flat |= {k: result.metrics[k] for k in ("n_train", "n_test", "slow_rate_train")}
        _log_to_mlflow(
            params={**result.params, "slow_threshold_hours": slow_threshold_hours},
            metrics=flat,
            artifacts=[model_path, metrics_path, reference_path],
            tags={"data_source": summary["data_source"]},
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the NYC 311 resolution-time model.")
    parser.add_argument("--synthetic", action="store_true", help="use generated fake data")
    parser.add_argument("--data", default=None, help="path to a downloaded 311 CSV")
    parser.add_argument("--slow-hours", type=float, default=config.SLOW_THRESHOLD_HOURS)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_PARAMS["learning_rate"])
    parser.add_argument("--max-iter", type=int, default=DEFAULT_PARAMS["max_iter"])
    parser.add_argument("--max-leaf-nodes", type=int, default=DEFAULT_PARAMS["max_leaf_nodes"])
    parser.add_argument("--no-mlflow", action="store_true", help="skip experiment tracking")
    args = parser.parse_args()

    result = run_training(
        data_path=Path(args.data) if args.data else None,
        synthetic=args.synthetic,
        slow_threshold_hours=args.slow_hours,
        params={
            "learning_rate": args.learning_rate,
            "max_iter": args.max_iter,
            "max_leaf_nodes": args.max_leaf_nodes,
        },
        log_to_mlflow=not args.no_mlflow,
    )

    m = result.metrics
    print(f"Rows: {m['n_train']} train / {m['n_test']} test")
    print(f"Slow requests (> {args.slow_hours} h): {m['slow_rate_train']:.1%} of train, "
          f"{m['slow_rate_test']:.1%} of test")
    print(f"{'':<10}{'accuracy':>10}{'precision':>10}{'recall':>10}{'f1':>10}{'roc_auc':>10}")
    for name in ("model", "baseline"):
        s = m[name]
        auc = f"{s['roc_auc']:.3f}" if s["roc_auc"] is not None else "n/a"
        print(f"{name:<10}{s['accuracy']:>10.3f}{s['precision']:>10.3f}"
              f"{s['recall']:>10.3f}{s['f1']:>10.3f}{auc:>10}")
    print(f"Saved model and reports to {config.MODELS_DIR}")


if __name__ == "__main__":
    main()
