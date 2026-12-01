# MLOps Engine: NYC 311 Resolution-Time Predictor

An end-to-end machine learning system that predicts whether a New York City 311
service request will be **slow to resolve**, built to show the engineering around the
model: automated training, experiment tracking, a validated API, drift monitoring,
automated tests, a container image, and CI.

The model itself is deliberately simple (a scikit-learn gradient boosting classifier).
The point of the project is everything that makes it reliable to train, ship, and monitor.

## What it does

Given a request at the moment it is filed (agency, complaint type, borough, how it was
submitted, and when), the API returns the probability that it will take longer than a
chosen number of hours to close (default: 72).

| Piece | What it demonstrates |
|---|---|
| `train.py` | Reproducible training, time-based evaluation, naive-baseline comparison, MLflow tracking |
| `api/` | FastAPI service, Pydantic input validation, `/health` with uptime and latency, `/drift` |
| `drift.py` | Population Stability Index (PSI) drift monitor, also usable from the command line |
| `tests/` | pytest suite with fixtures; runs on synthetic data, so no network is needed |
| `Dockerfile` | Small image, non-root user, health check |
| `.github/workflows/ci.yml` | Lint + tests on every push, then build the image and smoke-test it |

## Architecture

```
NYC Open Data --> scripts/download_data.py --> data/*.csv
                                                  |
                                          mlops_engine.train
                                  (split by time, train, evaluate, log to MLflow)
                                                  |
                          models/model.joblib + metrics.json + reference_stats.json
                                                  |
                                      FastAPI service (Docker)
                          POST /predict    GET /health    GET /drift
```

Training and serving only share the files in `models/`, so each can change independently.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e . -r requirements-dev.txt

# Try everything on fake data (no download):
python -m mlops_engine.train --synthetic --no-mlflow
uvicorn mlops_engine.api.main:app --reload             # open http://127.0.0.1:8000/docs

# Or use the real data:
python scripts/download_data.py --start 2025-01-01 --end 2025-06-30 --out data/nyc311_train.csv
python -m mlops_engine.train
mlflow ui --backend-store-uri sqlite:///mlflow.db      # open http://127.0.0.1:5000
```

## API

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "agency": "HPD", "complaint_type": "HEAT/HOT WATER", "borough": "BROOKLYN",
  "open_data_channel_type": "ONLINE", "created_at": "2025-03-04T14:30:00"
}'
```

- `POST /predict`: slow-probability for one request. Invalid input returns 422.
- `GET /health`: 200 with uptime, prediction count, and average/p95 latency; 503 if no model is loaded.
- `GET /drift`: compares recent requests with the training data (needs at least 100 requests).

## Drift monitoring

For each feature, the monitor compares the share of rows in each category now with the
shares seen in training, using the Population Stability Index. A score above 0.2 is flagged.

```bash
python scripts/download_data.py --start 2025-09-01 --end 2025-10-31 --out data/nyc311_monitor.csv
python -m mlops_engine.drift      # exits with code 1 if drift is detected
```

## Tests and CI

```bash
pytest
ruff check .
```

Every push runs lint and tests on Python 3.10 and 3.12, then trains a model on synthetic
data, builds the Docker image, starts it, and calls `/health` and `/predict`.

## Design decisions

- **Time-based split.** Train on earlier requests and test on later ones, as in real use.
- **No leakage.** Only information known when a request is filed is used. Fields such as
  `closed_date` and `status` are excluded.
- **Naive baseline.** The model is compared with always predicting the majority class.
- **Unseen categories are safe.** New complaint types do not crash the API; drift monitoring flags them.
- **Synthetic data for tests.** CI never depends on an external service.

## Results

Fill this in after your real training run:

| | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Model | | | | | |
| Always-majority baseline | | | | | |

## Limitations

- The city notes that 311 data does not present a full picture of 311 calls.
- Requests that were still open when the data was downloaded are excluded, which can bias
  the sample toward faster requests.
- The "slow" threshold is a choice, not a fact about the data.
- Drift monitoring covers input data only, not whether predictions are still accurate.
- The saved model is a pickle file. Only load model files you trained yourself.

## Data

New York City 311 Service Requests, published by the City of New York on NYC Open Data.
Check the portal's terms of use and cite it when you share results.
