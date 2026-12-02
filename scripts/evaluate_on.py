"""How well does the saved model do on a different period? (a real-world drift check)

Example:
    python scripts/evaluate_on.py --data data/nyc311_monitor.csv
"""

import argparse

import pandas as pd

from mlops_engine import config
from mlops_engine.data import clean_and_label
from mlops_engine.model_io import load_json, load_model
from mlops_engine.train import _scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the saved model on another CSV.")
    parser.add_argument("--data", default=str(config.MONITOR_DATA_PATH))
    args = parser.parse_args()

    model = load_model(config.MODEL_PATH)
    trained = load_json(config.METRICS_PATH)
    hours = trained["slow_threshold_hours"]

    df = clean_and_label(pd.read_csv(args.data), hours)
    x, y = df[config.FEATURE_COLUMNS], df[config.TARGET_COLUMN]
    now = _scores(y, model.predict(x), model.predict_proba(x)[:, 1])
    before = trained["model"]

    print(f"Rows: {len(df)}   slow requests (> {hours:g} h): {y.mean():.1%}")
    print(f"{'':<22}{'accuracy':>10}{'precision':>10}{'recall':>10}{'f1':>10}{'roc_auc':>10}")
    for name, s in (("training-period test", before), ("new period", now)):
        print(f"{name:<22}{s['accuracy']:>10.3f}{s['precision']:>10.3f}"
              f"{s['recall']:>10.3f}{s['f1']:>10.3f}{s['roc_auc']:>10.3f}")


if __name__ == "__main__":
    main()
