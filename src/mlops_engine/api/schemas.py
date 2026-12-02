"""What valid input and output look like. Pydantic rejects anything else with a 422."""

from datetime import datetime
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, field_validator

# Written out by hand so the allowed values show up in the auto-generated docs.
# Keep in sync with config.BOROUGHS and config.CHANNELS (a test checks this).
Borough = Literal["MANHATTAN", "BROOKLYN", "QUEENS", "BRONX", "STATEN ISLAND", "UNSPECIFIED"]
Channel = Literal["PHONE", "ONLINE", "MOBILE", "OTHER", "UNKNOWN"]

# The training data is in New York local time, so hour and weekday must be too.
NEW_YORK = ZoneInfo("America/New_York")


class PredictionRequest(BaseModel):
    """One new 311 request, described by what is known when it is filed."""

    model_config = ConfigDict(
        extra="forbid",  # unknown fields are errors, so typos are caught early
        json_schema_extra={
            "examples": [
                {
                    "agency": "HPD",
                    "complaint_type": "HEAT/HOT WATER",
                    "borough": "BROOKLYN",
                    "open_data_channel_type": "ONLINE",
                    "created_at": "2025-03-04T14:30:00",
                }
            ]
        },
    )

    agency: str = Field(min_length=2, max_length=20, description="Responding agency, e.g. HPD")
    complaint_type: str = Field(min_length=2, max_length=100, description="e.g. HEAT/HOT WATER")
    borough: Borough
    open_data_channel_type: Channel
    created_at: datetime = Field(description="When the request was filed (ISO 8601)")

    @field_validator("agency", "complaint_type", "borough", "open_data_channel_type", mode="before")
    @classmethod
    def _normalise_text(cls, value):
        # The training data is upper-cased, so we upper-case incoming text the same way.
        return value.strip().upper() if isinstance(value, str) else value

    def to_feature_row(self) -> dict:
        """The exact columns the model was trained on.

        A timestamp with a timezone (for example UTC) is converted to New York time first.
        A timestamp without a timezone is assumed to already be New York time.
        """
        created = self.created_at
        if created.tzinfo is not None:
            created = created.astimezone(NEW_YORK)
        return {
            "agency": self.agency,
            "complaint_type": self.complaint_type,
            "borough": self.borough,
            "open_data_channel_type": self.open_data_channel_type,
            "hour": created.hour,
            "weekday": created.weekday(),
        }


class PredictionResponse(BaseModel):
    slow_probability: float = Field(ge=0, le=1)
    is_slow: bool
    slow_threshold_hours: float


class HealthResponse(BaseModel):
    # Fields starting with "model_" clash with pydantic's reserved prefix; opt out.
    model_config = ConfigDict(protected_namespaces=())

    status: Literal["ok", "degraded"]
    model_loaded: bool
    uptime_seconds: float
    started_at: datetime
    total_predictions: int
    avg_latency_ms: float | None
    p95_latency_ms: float | None


class FeatureDrift(BaseModel):
    psi: float
    drifted: bool


class DriftResponse(BaseModel):
    status: Literal["ok", "drift_detected", "insufficient_data"]
    n_rows: int
    min_rows_required: int
    threshold: float
    features: dict[str, FeatureDrift]
    drifted_features: list[str]


class DriftHistoryResponse(BaseModel):
    """The most recent drift checks, newest first."""

    records: list[dict]
