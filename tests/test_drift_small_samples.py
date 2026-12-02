"""Drift checks must not cry wolf on small samples, and must still catch real shifts."""

import numpy as np
import pandas as pd

from mlops_engine import config
from mlops_engine.drift import _OTHER, _group_rare, check_drift, compute_reference_stats

N_TYPES = 150
WEIGHTS = 1 / np.arange(1, N_TYPES + 1) ** 1.1  # a few common types, a long rare tail
WEIGHTS = WEIGHTS / WEIGHTS.sum()


def _frame(rng, n, weights=WEIGHTS):
    return pd.DataFrame(
        {
            "agency": "A",
            "complaint_type": rng.choice(len(weights), size=n, p=weights).astype(str),
            "borough": "X",
            "open_data_channel_type": "PHONE",
            "hour": rng.integers(0, 24, size=n),
            "weekday": rng.integers(0, 7, size=n),
        }
    )


def test_rare_categories_share_one_bucket():
    shares = {"A": 0.6, "B": 0.38, "C": 0.01, "D": 0.01}
    grouped = _group_rare(shares, keep={"A", "B"})
    assert grouped == {"A": 0.6, "B": 0.38, _OTHER: 0.02}


def test_same_distribution_does_not_alarm_at_minimum_window():
    rng = np.random.default_rng(1)
    reference = compute_reference_stats(_frame(rng, 100_000))
    alarms = [
        check_drift(reference, _frame(rng, config.DRIFT_MIN_ROWS))["drift_detected"]
        for _ in range(100)
    ]
    assert not any(alarms)


def test_real_shift_is_still_detected_at_minimum_window():
    rng = np.random.default_rng(2)
    reference = compute_reference_stats(_frame(rng, 100_000))
    shifted = WEIGHTS.copy()
    shifted[0] *= 0.1  # the most common complaint nearly disappears
    shifted[3] *= 8  # another one surges
    shifted = shifted / shifted.sum()
    report = check_drift(reference, _frame(rng, config.DRIFT_MIN_ROWS, shifted))
    assert "complaint_type" in report["drifted_features"]
