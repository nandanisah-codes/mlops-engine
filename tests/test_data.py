import pandas as pd
import pytest

from mlops_engine import config
from mlops_engine.data import clean_and_label, make_synthetic, time_split


def _raw(rows):
    """Build a tiny raw table: each row is (created, closed, borough)."""
    return pd.DataFrame(
        {
            "unique_key": range(len(rows)),
            "created_date": [r[0] for r in rows],
            "closed_date": [r[1] for r in rows],
            "agency": "HPD",
            "complaint_type": "Plumbing",
            "borough": [r[2] for r in rows],
            "open_data_channel_type": "PHONE",
        }
    )


def test_label_uses_the_threshold():
    raw = _raw(
        [
            ("2025-01-01 10:00", "2025-01-01 20:00", "QUEENS"),  # 10 hours -> fast
            ("2025-01-01 10:00", "2025-01-05 10:00", "QUEENS"),  # 96 hours -> slow
        ]
    )
    cleaned = clean_and_label(raw, slow_threshold_hours=72)
    assert cleaned[config.TARGET_COLUMN].tolist() == [0, 1]


def test_open_and_impossible_requests_are_dropped():
    raw = _raw(
        [
            ("2025-01-01 10:00", None, "QUEENS"),                 # still open
            ("2025-01-02 10:00", "2025-01-01 10:00", "QUEENS"),   # closed before opened
            ("2025-01-03 10:00", "2025-01-03 12:00", "QUEENS"),   # fine
        ]
    )
    assert len(clean_and_label(raw)) == 1


def test_text_is_normalised_and_gaps_filled():
    raw = _raw([("2025-01-01 10:00", "2025-01-01 12:00", "  brooklyn "),
                ("2025-01-01 11:00", "2025-01-01 13:00", None)])
    cleaned = clean_and_label(raw)
    assert cleaned["borough"].tolist() == ["BROOKLYN", "UNSPECIFIED"]


def test_time_features_come_from_created_date():
    raw = _raw([("2025-03-04 14:30", "2025-03-04 16:00", "BRONX")])  # a Tuesday
    row = clean_and_label(raw).iloc[0]
    assert row["hour"] == 14
    assert row["weekday"] == 1


def test_missing_columns_give_a_clear_error():
    with pytest.raises(ValueError, match="missing required columns"):
        clean_and_label(pd.DataFrame({"created_date": ["2025-01-01"]}))


def test_no_leakage_columns_in_features():
    forbidden = {"closed_date", "resolution_hours", "status", config.TARGET_COLUMN}
    assert forbidden.isdisjoint(config.FEATURE_COLUMNS)


def test_time_split_never_trains_on_the_future(synthetic_df):
    train, test = time_split(synthetic_df, 0.2)
    assert train["created_date"].max() <= test["created_date"].min()
    assert len(train) + len(test) == len(synthetic_df)


def test_time_split_rejects_bad_fraction(synthetic_df):
    with pytest.raises(ValueError):
        time_split(synthetic_df, 1.5)


def test_synthetic_data_is_reproducible():
    pd.testing.assert_frame_equal(make_synthetic(seed=1), make_synthetic(seed=1))
