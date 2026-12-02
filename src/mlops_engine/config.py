"""Central configuration: every path and setting is defined once, here."""

import os
from pathlib import Path

# src/mlops_engine/config.py -> parents[2] is the project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Environment variables override defaults. This matters in Docker,
# where folders live somewhere different than on your laptop.
DATA_DIR = Path(os.getenv("DATA_DIR", PROJECT_ROOT / "data"))
TRAIN_DATA_PATH = DATA_DIR / "nyc311_train.csv"      # period the model learns from
MONITOR_DATA_PATH = DATA_DIR / "nyc311_monitor.csv"  # later period used to test drift

MODELS_DIR = Path(os.getenv("MODELS_DIR", PROJECT_ROOT / "models"))
MODEL_PATH = MODELS_DIR / "model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
REFERENCE_STATS_PATH = MODELS_DIR / "reference_stats.json"  # training-data summary for drift checks
DRIFT_HISTORY_PATH = MODELS_DIR / "drift_history.jsonl"  # one line per drift check
ALERTS_PATH = MODELS_DIR / "alerts.log"  # one line per drift alert
REGISTRY_DIR = MODELS_DIR / "registry"  # saved model versions and which one is the champion
AUDIT_LOG_PATH = MODELS_DIR / "audit_log.jsonl"  # every promotion, rejection and rollback

# as_posix() keeps the URI valid on Windows too (forward slashes, no backslashes).
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI", f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
)
EXPERIMENT_NAME = "nyc311-resolution-predictor"

# ---- The prediction task -------------------------------------------------
# Label: 1 if a request took longer than this many hours to close, else 0.
# 72 is a starting guess. Look at the class balance printed by training and
# adjust it (use --slow-hours) so both classes are reasonably common.
SLOW_THRESHOLD_HOURS = float(os.getenv("SLOW_THRESHOLD_HOURS", "72"))
TARGET_COLUMN = "is_slow"

# ---- Features: only facts known at the moment a request is filed ---------
CATEGORICAL_FEATURES = [
    "agency",                   # which city agency handles it (e.g. NYPD, DOT)
    "complaint_type",           # what the complaint is about (e.g. NOISE - RESIDENTIAL)
    "borough",                  # MANHATTAN, BROOKLYN, QUEENS, BRONX, STATEN ISLAND
    "open_data_channel_type",   # how it was filed: PHONE, ONLINE, MOBILE, ...
]
# Built from the request's creation timestamp:
NUMERIC_FEATURES = [
    "hour",     # hour of day, 0-23
    "weekday",  # 0 = Monday ... 6 = Sunday
]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# Columns we need from the city's data to build features and the label.
RAW_COLUMNS = ["unique_key", "created_date", "closed_date", *CATEGORICAL_FEATURES]

# Deliberately NOT used as features (the model must never see these):
#   closed_date, status, resolution_description, resolution_action_updated_date
#       -> only known AFTER resolution (data leakage)
#   due_date -> set by the agency and tied to the outcome
#   latitude, longitude, incident_address, street names
#       -> privacy-sensitive and too fine-grained
#   month -> with a time-based split the test months never appear in training,
#            and it would make drift alerts fire for calendar reasons alone

# Values the API accepts (the data is upper-cased during cleaning).
BOROUGHS = ["MANHATTAN", "BROOKLYN", "QUEENS", "BRONX", "STATEN ISLAND", "UNSPECIFIED"]
CHANNELS = ["PHONE", "ONLINE", "MOBILE", "OTHER", "UNKNOWN"]

RANDOM_STATE = 42     # fixed seed so results are reproducible
TEST_FRACTION = 0.2   # the LAST 20% of the timeline is held out for testing

# ---- Drift monitoring ------------------------------------------------------
# A feature is flagged if its PSI (Population Stability Index) exceeds this.
# 0.2 is a common rule of thumb for "meaningful shift".
DRIFT_PSI_THRESHOLD = 0.2
DRIFT_MIN_ROWS = 500       # don't judge drift on fewer recent requests than this
DRIFT_MIN_CATEGORY_SHARE = 0.01  # categories rarer than 1% of training rows share one bucket
DRIFT_WINDOW_SIZE = 1000   # the API remembers this many most recent inputs
DRIFT_RECORD_MIN_SECONDS = 60  # the API saves at most one drift record per minute

# ---- Model promotion -------------------------------------------------------
# A new ("challenger") model replaces the current ("champion") one only if its ROC-AUC is
# higher by at least this margin, measured on the same recent requests.
PROMOTION_MARGIN = 0.002
# ...and only if there are at least this many requests newer than the champion's training data.
MIN_COMPARISON_ROWS = 200

# ---- Admin key -------------------------------------------------------------
# Rollback and reload through the API need this key. The key itself is never stored in
# the code: set it as an environment variable. If it is not set, those actions are off.
ADMIN_KEY_ENV = "ADMIN_API_KEY"
