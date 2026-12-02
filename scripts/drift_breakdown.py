"""Which categories caused a drift alert? Prints the biggest contributors to PSI.

Example:
    python scripts/drift_breakdown.py --feature complaint_type --data data/nyc311_monitor.csv
"""

import argparse
import math

import pandas as pd

from mlops_engine import config
from mlops_engine.data import clean_and_label
from mlops_engine.drift import _EPSILON, _shares
from mlops_engine.model_io import load_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Show what drove the drift for one feature.")
    parser.add_argument("--feature", default="complaint_type", choices=config.FEATURE_COLUMNS)
    parser.add_argument("--data", default=str(config.MONITOR_DATA_PATH))
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args()

    reference = load_json(config.REFERENCE_STATS_PATH)["features"][args.feature]
    current = _shares(clean_and_label(pd.read_csv(args.data))[args.feature])

    rows = []
    for category in set(reference) | set(current):
        e, a = reference.get(category, 0.0), current.get(category, 0.0)
        part = (max(a, _EPSILON) - max(e, _EPSILON)) * math.log(
            max(a, _EPSILON) / max(e, _EPSILON)
        )
        rows.append((part, category, e, a))
    rows.sort(reverse=True)
    total = sum(r[0] for r in rows)

    print(f"Feature: {args.feature}   total PSI = {total:.3f}")
    print(f"{'category':<40}{'training':>10}{'new data':>10}{'PSI part':>10}")
    for part, category, e, a in rows[: args.top]:
        print(f"{category[:38]:<40}{e:>10.2%}{a:>10.2%}{part:>10.3f}")
    only_new = sum(a for _, c, e, a in rows if e == 0.0)
    print(f"\nShare of new data in categories never seen in training: {only_new:.2%}")


if __name__ == "__main__":
    main()
