"""Send fake prediction requests to a running API, to demo /health and /drift.

Start the API first (uvicorn mlops_engine.api.main:app), then run:

    python scripts/send_traffic.py

All requests are identical, so the traffic looks nothing like the training data
and /drift should report drift once enough requests have arrived.
"""

import argparse
import json
import urllib.request

PAYLOAD = {
    "agency": "HPD",
    "complaint_type": "HEAT/HOT WATER",
    "borough": "BROOKLYN",
    "open_data_channel_type": "ONLINE",
    "created_at": "2026-03-04T14:30:00",
}


def call(base_url: str, path: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(
        base_url + path, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.load(response)


def main() -> None:
    parser = argparse.ArgumentParser(description="Send fake traffic to the API.")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--count", type=int, default=120)
    args = parser.parse_args()

    for _ in range(args.count):
        call(args.url, "/predict", PAYLOAD)
    print(f"Sent {args.count} requests.\n")

    print("/health:")
    print(json.dumps(call(args.url, "/health"), indent=2))

    drift = call(args.url, "/drift")
    print(f"\n/drift status: {drift['status']}")
    print("Drifted features:", drift["drifted_features"] or "none")


if __name__ == "__main__":
    main()
