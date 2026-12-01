"""Input validation tests. These need only pydantic, not the web server."""

from typing import get_args

import pytest
from pydantic import ValidationError

from mlops_engine import config
from mlops_engine.api.schemas import Borough, Channel, PredictionRequest


def test_valid_request_is_accepted(valid_payload):
    request = PredictionRequest(**valid_payload)
    assert request.borough == "BROOKLYN"


def test_text_is_stripped_and_upper_cased(valid_payload):
    valid_payload["agency"] = "  hpd "
    valid_payload["borough"] = "brooklyn"
    request = PredictionRequest(**valid_payload)
    assert request.agency == "HPD"
    assert request.borough == "BROOKLYN"


def test_features_are_derived_from_created_at(valid_payload):
    row = PredictionRequest(**valid_payload).to_feature_row()  # 2025-03-04 is a Tuesday
    assert row["hour"] == 14
    assert row["weekday"] == 1
    assert list(row) == config.FEATURE_COLUMNS


@pytest.mark.parametrize(
    "field, bad_value",
    [
        ("borough", "ATLANTIS"),
        ("open_data_channel_type", "CARRIER PIGEON"),
        ("created_at", "not-a-date"),
        ("agency", ""),
        ("complaint_type", "X" * 101),
    ],
)
def test_bad_values_are_rejected(valid_payload, field, bad_value):
    valid_payload[field] = bad_value
    with pytest.raises(ValidationError):
        PredictionRequest(**valid_payload)


def test_missing_field_is_rejected(valid_payload):
    del valid_payload["created_at"]
    with pytest.raises(ValidationError):
        PredictionRequest(**valid_payload)


def test_unknown_field_is_rejected(valid_payload):
    valid_payload["zip_code"] = "10001"
    with pytest.raises(ValidationError):
        PredictionRequest(**valid_payload)


def test_allowed_values_match_the_config():
    assert list(get_args(Borough)) == config.BOROUGHS
    assert list(get_args(Channel)) == config.CHANNELS
