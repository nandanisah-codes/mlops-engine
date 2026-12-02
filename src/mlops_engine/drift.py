"""Data drift monitoring: has the incoming data changed since training?

We use the Population Stability Index (PSI). For each feature we compare the
share of rows in every category now against the shares seen during training.
A PSI near 0 means "looks the same"; above ~0.2 means "meaningful shift".
Numeric features (hour, weekday) have few distinct values, so we treat them as
categories too, which keeps the code simple.
"""

import argparse
import math
import sys

import pandas as pd

from mlops_engine import config

_EPSILON = 1e-4  # stand-in share for a category that is missing on one side
_OTHER = "__OTHER__"  # bucket for rare categories


def _shares(series: pd.Series) -> dict[str, float]:
    """Share of rows per category, e.g. {"PHONE": 0.6, "ONLINE": 0.4}."""
    shares = series.astype(str).value_counts(normalize=True)
    return {str(category): float(share) for category, share in shares.items()}


def compute_reference_stats(df: pd.DataFrame) -> dict:
    """Summarise the training data so we can compare against it later."""
    return {
        "n_rows": int(len(df)),
        "features": {name: _shares(df[name]) for name in config.FEATURE_COLUMNS},
    }


def _group_rare(shares: dict[str, float], keep: set[str]) -> dict[str, float]:
    """Keep the common categories; add every other category's share into one bucket."""
    grouped = {c: s for c, s in shares.items() if c in keep}
    rest = sum(s for c, s in shares.items() if c not in keep)
    if rest > 0:
        grouped[_OTHER] = rest
    return grouped


def psi(expected: dict[str, float], actual: dict[str, float]) -> float:
    """Population Stability Index between two category-share dictionaries."""
    total = 0.0
    for category in set(expected) | set(actual):
        e = max(expected.get(category, 0.0), _EPSILON)
        a = max(actual.get(category, 0.0), _EPSILON)
        total += (a - e) * math.log(a / e)
    return total


def check_drift(
    reference_stats: dict,
    current: pd.DataFrame,
    threshold: float = config.DRIFT_PSI_THRESHOLD,
) -> dict:
    """Compare recent rows with the training summary, feature by feature."""
    features = {}
    for name in config.FEATURE_COLUMNS:
        reference = reference_stats["features"][name]
        # Rare categories (for example a complaint type that is 0.02% of requests) make
        # PSI jump around on small samples, so both sides share one "other" bucket.
        keep = {c for c, s in reference.items() if s >= config.DRIFT_MIN_CATEGORY_SHARE}
        score = psi(_group_rare(reference, keep), _group_rare(_shares(current[name]), keep))
        features[name] = {"psi": round(score, 4), "drifted": score > threshold}

    drifted = [name for name, info in features.items() if info["drifted"]]
    return {
        "n_rows": int(len(current)),
        "threshold": threshold,
        "features": features,
        "drifted_features": drifted,
        "drift_detected": bool(drifted),
    }


def main() -> None:
    """Command line: check a CSV of newer requests against the saved training summary."""
    from mlops_engine.data import clean_and_label
    from mlops_engine.model_io import load_json
    from mlops_engine.monitoring import record_drift_check

    parser = argparse.ArgumentParser(description="Check a CSV of 311 data for drift.")
    parser.add_argument("--data", default=str(config.MONITOR_DATA_PATH))
    parser.add_argument("--threshold", type=float, default=config.DRIFT_PSI_THRESHOLD)
    parser.add_argument("--no-record", action="store_true", help="do not save history or alerts")
    args = parser.parse_args()

    reference = load_json(config.REFERENCE_STATS_PATH)
    current = clean_and_label(pd.read_csv(args.data))
    report = check_drift(reference, current, args.threshold)
    if not args.no_record:
        record_drift_check(
            report, config.DRIFT_HISTORY_PATH, config.ALERTS_PATH, source=f"cli:{args.data}"
        )

    print(f"Checked {report['n_rows']} rows against {reference['n_rows']} training rows")
    for name, info in report["features"].items():
        flag = "DRIFT" if info["drifted"] else "ok"
        print(f"  {name:<24} PSI = {info['psi']:<8} {flag}")
    print("Result:", "DRIFT DETECTED" if report["drift_detected"] else "no drift")

    if not args.no_record:
        if report["drift_detected"]:
            print(f"ALERT saved to {config.ALERTS_PATH}")
        print(f"Check saved to {config.DRIFT_HISTORY_PATH}")
    sys.exit(1 if report["drift_detected"] else 0)


if __name__ == "__main__":
    main()
