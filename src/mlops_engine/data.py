"""Loading, cleaning, labelling and splitting the NYC 311 data."""

from pathlib import Path

import numpy as np
import pandas as pd

from mlops_engine import config

# What a cleaned dataset looks like: timestamp, features, the raw duration, and the label.
CLEAN_COLUMNS = [
    "created_date",
    *config.FEATURE_COLUMNS,
    "resolution_hours",
    config.TARGET_COLUMN,
]

_CATEGORICAL_DEFAULTS = {
    "agency": "UNKNOWN",
    "complaint_type": "UNKNOWN",
    "borough": "UNSPECIFIED",
    "open_data_channel_type": "UNKNOWN",
}


def clean_and_label(
    raw: pd.DataFrame, slow_threshold_hours: float = config.SLOW_THRESHOLD_HOURS
) -> pd.DataFrame:
    """Turn raw 311 rows into a model-ready table sorted by time.

    Steps: keep the columns we need, parse timestamps, drop requests that are
    still open (no closed_date) or have impossible durations, normalise text,
    build the hour/weekday features, and create the is_slow label.
    """
    missing = [c for c in config.RAW_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"Raw data is missing required columns: {missing}")

    df = raw[config.RAW_COLUMNS].copy()
    df["created_date"] = pd.to_datetime(df["created_date"], errors="coerce")
    df["closed_date"] = pd.to_datetime(df["closed_date"], errors="coerce")

    # Still-open requests have no outcome yet, so they cannot be labelled.
    df = df.dropna(subset=["created_date", "closed_date"])

    hours = (df["closed_date"] - df["created_date"]).dt.total_seconds() / 3600
    df = df.assign(resolution_hours=hours)
    df = df[df["resolution_hours"] >= 0]  # closed before it was opened = bad record

    for column, default in _CATEGORICAL_DEFAULTS.items():
        cleaned = df[column].astype("string").str.strip().str.upper()
        cleaned = cleaned.fillna(default).replace("", default)
        df[column] = cleaned.astype(object)

    df["hour"] = df["created_date"].dt.hour
    df["weekday"] = df["created_date"].dt.day_of_week
    df[config.TARGET_COLUMN] = (df["resolution_hours"] > slow_threshold_hours).astype(int)

    df = df.sort_values("created_date").reset_index(drop=True)
    return df[CLEAN_COLUMNS]


def time_split(
    df: pd.DataFrame, test_fraction: float = config.TEST_FRACTION
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by time: train on the past, test on the future (never shuffle)."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    ordered = df.sort_values("created_date").reset_index(drop=True)
    cut = int(len(ordered) * (1 - test_fraction))
    if cut == 0 or cut == len(ordered):
        raise ValueError("Not enough rows to make both a train and a test set")
    return ordered.iloc[:cut].copy(), ordered.iloc[cut:].copy()


# ---- Synthetic data (used by tests, CI, and Docker; no network needed) -----

# (agency, complaint type, chance the request is slow)
_SYNTHETIC_COMPLAINTS = [
    ("NYPD", "Noise - Residential", 0.05),
    ("NYPD", "Illegal Parking", 0.10),
    ("HPD", "HEAT/HOT WATER", 0.30),
    ("HPD", "PLUMBING", 0.55),
    ("DOT", "Street Condition", 0.65),
    ("DSNY", "Missed Collection", 0.20),
    ("DEP", "Water System", 0.40),
    ("DOB", "General Construction/Plumbing", 0.75),
]
_SYNTHETIC_BOROUGHS = ["MANHATTAN", "BROOKLYN", "QUEENS", "BRONX", "STATEN ISLAND"]
_SYNTHETIC_CHANNELS = ["PHONE", "ONLINE", "MOBILE", "OTHER"]


def make_synthetic(
    n_rows: int = 4000,
    seed: int = config.RANDOM_STATE,
    start: str = "2025-01-06",
    days: int = 60,
    shifted: bool = False,
) -> pd.DataFrame:
    """Create fake 311 rows with the same columns as the real data.

    Slow requests take 80+ hours and fast ones under 60, so the default
    72-hour threshold separates them cleanly. About 1% of rows are "still open".
    With shifted=True the complaint mix changes (lots more heat/hot water
    complaints), which is how the tests simulate drift.
    """
    rng = np.random.default_rng(seed)
    n_types = len(_SYNTHETIC_COMPLAINTS)

    if shifted:
        weights = np.array([1, 1, 12, 1, 1, 1, 1, 1], dtype=float)
    else:
        weights = np.array([4, 3, 3, 2, 3, 3, 2, 1], dtype=float)
    weights = weights / weights.sum()

    type_index = rng.choice(n_types, size=n_rows, p=weights)
    agencies = [_SYNTHETIC_COMPLAINTS[i][0] for i in type_index]
    complaints = [_SYNTHETIC_COMPLAINTS[i][1] for i in type_index]
    base_slow = np.array([_SYNTHETIC_COMPLAINTS[i][2] for i in type_index])

    channels = rng.choice(_SYNTHETIC_CHANNELS, size=n_rows, p=[0.5, 0.25, 0.2, 0.05])
    boroughs = rng.choice(_SYNTHETIC_BOROUGHS, size=n_rows, p=[0.2, 0.3, 0.28, 0.18, 0.04])

    # Online requests are a little slower, to give the model another signal.
    slow_probability = np.clip(base_slow + np.where(channels == "ONLINE", 0.1, 0.0), 0, 0.95)
    is_slow = rng.random(n_rows) < slow_probability
    duration_hours = np.where(
        is_slow,
        80 + rng.exponential(60, size=n_rows),
        rng.uniform(0.5, 60, size=n_rows),
    )

    offsets = rng.uniform(0, days * 24 * 3600, size=n_rows)
    created = pd.Timestamp(start) + pd.to_timedelta(offsets, unit="s")
    closed = created + pd.to_timedelta(duration_hours, unit="h")
    still_open = rng.random(n_rows) < 0.01
    closed = pd.Series(closed).mask(still_open)

    return pd.DataFrame(
        {
            "unique_key": np.arange(n_rows),
            "created_date": created,
            "closed_date": closed,
            "agency": agencies,
            "complaint_type": complaints,
            "borough": boroughs,
            "open_data_channel_type": channels,
        }
    )


# ---- One entry point for "give me clean training data" --------------------


def load_training_data(
    path: Path | None = None,
    synthetic: bool = False,
    slow_threshold_hours: float = config.SLOW_THRESHOLD_HOURS,
) -> pd.DataFrame:
    """Return cleaned, labelled data from the real CSV or from the generator."""
    if synthetic:
        return clean_and_label(make_synthetic(), slow_threshold_hours)

    path = Path(path) if path else config.TRAIN_DATA_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"No data file at {path}. Download it first with scripts/download_data.py, "
            "or run training with --synthetic to try the pipeline on fake data."
        )
    return clean_and_label(pd.read_csv(path), slow_threshold_hours)
