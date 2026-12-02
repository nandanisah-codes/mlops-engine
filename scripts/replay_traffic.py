"""Send real historical 311 requests to the running API, so the dashboard has traffic.

This replays rows from a CSV you downloaded earlier (for example the July-August
file). They are real past requests, but they are being sent now, so the dashboard
shows how that period's request mix compares with the training data. It does not
send the outcome (closed date); the API never sees it.

    python scripts/replay_traffic.py --data data/nyc311_monitor.csv --n 1000
"""

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

from mlops_engine.data import load_training_data

FIELDS = ["agency", "complaint_type", "borough", "open_data_channel_type"]


def rows_to_payloads(df: pd.DataFrame) -> list[dict]:
    """Turn cleaned rows into the JSON bodies /predict expects."""
    payloads = []
    for _, row in df.iterrows():
        payload = {name: str(row[name]) for name in FIELDS}
        payload["created_at"] = pd.Timestamp(row["created_date"]).isoformat()
        payloads.append(payload)
    return payloads


def send(url: str, payload: dict) -> int:
    """POST one request. Returns the HTTP status code."""
    request = urllib.request.Request(
        url.rstrip("/") + "/predict",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status
    except urllib.error.HTTPError as exc:
        return exc.code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", required=True, help="a downloaded 311 CSV")
    parser.add_argument("--n", type=int, default=1000, help="how many requests to send")
    parser.add_argument("--url", default="http://127.0.0.1:8001", help="where the API runs")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = load_training_data(Path(args.data), False)
    sample = df.sample(n=min(args.n, len(df)), random_state=args.seed)
    payloads = rows_to_payloads(sample)

    accepted = refused = 0
    for number, payload in enumerate(payloads, start=1):
        try:
            status = send(args.url, payload)
        except (urllib.error.URLError, OSError) as exc:
            print(f"Cannot reach the API at {args.url}: {exc}")
            print("Start it first: python -m uvicorn mlops_engine.api.main:app --port 8001")
            return 1
        if status == 200:
            accepted += 1
        else:
            refused += 1
        if number % 250 == 0:
            print(f"  sent {number} of {len(payloads)}")

    print(f"Done. Accepted {accepted}, refused {refused} (the API rejected the refused rows).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
