"""The same moment must give the same features, whatever timezone it is written in."""

from mlops_engine.api.schemas import PredictionRequest

BASE = {
    "agency": "HPD",
    "complaint_type": "HEAT/HOT WATER",
    "borough": "BROOKLYN",
    "open_data_channel_type": "ONLINE",
}


def _row(created_at: str) -> dict:
    return PredictionRequest(**BASE, created_at=created_at).to_feature_row()


def test_utc_and_new_york_give_same_features():
    local = _row("2026-03-04T14:30:00-05:00")
    utc = _row("2026-03-04T19:30:00+00:00")
    assert local == utc
    assert local["hour"] == 14


def test_utc_time_after_midnight_moves_to_previous_new_york_day():
    # 02:00 UTC on Thursday 5 March is 21:00 on Wednesday 4 March in New York.
    row = _row("2026-03-05T02:00:00+00:00")
    assert row["hour"] == 21
    assert row["weekday"] == 2  # Wednesday


def test_summer_time_is_handled():
    # In July New York is UTC-4, not UTC-5.
    assert _row("2026-07-01T16:00:00+00:00")["hour"] == 12


def test_time_without_timezone_is_used_as_given():
    assert _row("2026-03-04T14:30:00")["hour"] == 14
