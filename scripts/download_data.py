"""Resumable downloader for the NYC 311 dataset (Socrata id erm2-nwe9).

Each day is saved to its own file (data/raw/YYYY-MM-DD.csv). If the script
fails or you press Ctrl+C, run the same command again: days that are already
saved are skipped. At the end all day files are merged into one CSV.

Optional: set SOCRATA_APP_TOKEN (free, from data.cityofnewyork.us) to get
higher rate limits.

Example:
    python scripts/download_data.py --start 2026-01-01 --end 2026-06-30 \
        --step 6 --out data/nyc311_train.csv
"""

from __future__ import annotations

import argparse
import csv
import http.client
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, timedelta
from pathlib import Path

BASE_URL = "https://data.cityofnewyork.us/resource/erm2-nwe9.csv"
COLUMNS = [
    "unique_key",
    "created_date",
    "closed_date",
    "status",
    "agency",
    "complaint_type",
    "borough",
    "open_data_channel_type",
]
ROW_LIMIT = 50000


def days_in_range(start: date, end: date, step: int = 1) -> list[date]:
    """Dates from start to end (inclusive), every `step` days."""
    if step < 1:
        raise ValueError("step must be >= 1")
    out = []
    d = start
    while d <= end:
        out.append(d)
        d += timedelta(days=step)
    return out


def build_url(day: date) -> str:
    nxt = day + timedelta(days=1)
    where = (
        "closed_date IS NOT NULL "
        f"AND created_date >= '{day.isoformat()}T00:00:00' "
        f"AND created_date < '{nxt.isoformat()}T00:00:00'"
    )
    params = {
        "$select": ",".join(COLUMNS),
        "$where": where,
        "$order": "created_date",
        "$limit": str(ROW_LIMIT),
    }
    return BASE_URL + "?" + urllib.parse.urlencode(params)


def fetch_day(
    day: date,
    token: str | None = None,
    timeout: int = 120,
    retries: int = 6,
    sleep=time.sleep,
) -> str:
    """Download one day as CSV text, with exponential backoff and 429 handling."""
    url = build_url(day)
    headers = {"User-Agent": "mlops-engine-student-project"}
    if token:
        headers["X-App-Token"] = token
    last_error: Exception | None = None
    for attempt in range(retries):
        wait = min(5 * 2**attempt, 120)  # 5, 10, 20, 40, 80, 120 seconds
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            last_error = e
            if e.code == 429:
                retry_after = e.headers.get("Retry-After") if e.headers else None
                wait = int(retry_after) if retry_after and retry_after.isdigit() else 60
            elif e.code < 500:
                raise  # a 4xx other than 429 will not fix itself
        except (urllib.error.URLError, OSError, http.client.HTTPException) as e:
            # OSError covers TimeoutError, socket errors and connection resets
            last_error = e
        if attempt < retries - 1:
            print(f"    attempt {attempt + 1}/{retries} failed ({last_error}); waiting {wait}s")
            sleep(wait)
    raise RuntimeError(f"giving up on {day}: {last_error}")


def download_days(days, raw_dir: Path, fetch, pause: float = 1.0, sleep=time.sleep):
    """Save each day to raw_dir/<day>.csv, skipping days already saved.

    `fetch(day) -> str` is injected so tests can run without the network.
    Returns (downloaded, skipped, failed) lists of days.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    downloaded, skipped, failed = [], [], []
    for i, day in enumerate(days, 1):
        path = raw_dir / f"{day.isoformat()}.csv"
        if path.exists():
            skipped.append(day)
            print(f"[{i}/{len(days)}] {day} already saved, skipping")
            continue
        try:
            text = fetch(day)
        except RuntimeError as e:
            failed.append(day)
            print(f"[{i}/{len(days)}] {day} FAILED: {e}")
            continue
        tmp = path.with_suffix(".tmp")
        tmp.write_text(text, encoding="utf-8", newline="")
        tmp.replace(path)  # a half-written file is never mistaken for a finished day
        downloaded.append(day)
        print(f"[{i}/{len(days)}] {day} saved ({max(text.count(chr(10)) - 1, 0)} rows)")
        sleep(pause)
    return downloaded, skipped, failed


def merge_days(days, raw_dir: Path, out: Path) -> int:
    """Merge saved day files into one CSV (header written once). Returns row count."""
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    writer = None
    with out.open("w", encoding="utf-8", newline="") as f_out:
        for day in days:
            path = raw_dir / f"{day.isoformat()}.csv"
            if not path.exists():
                continue
            with path.open("r", encoding="utf-8", newline="") as f_in:
                reader = csv.reader(f_in)
                header = next(reader, None)
                if not header:
                    continue
                if writer is None:
                    writer = csv.writer(f_out)
                    writer.writerow(header)
                for row in reader:
                    writer.writerow(row)
                    rows += 1
    return rows


def print_summary(out: Path, slow_hours: float) -> None:
    import pandas as pd

    df = pd.read_csv(out, usecols=["created_date", "closed_date"])
    created = pd.to_datetime(df["created_date"], errors="coerce")
    closed = pd.to_datetime(df["closed_date"], errors="coerce")
    hours = (closed - created).dt.total_seconds() / 3600
    hours = hours[hours >= 0].dropna()
    print("\n=== Summary ===")
    print(f"rows: {len(df)}")
    print(f"created_date range: {created.min()} -> {created.max()}")
    for q in (0.5, 0.75, 0.9, 0.95):
        print(f"resolution hours p{int(q * 100)}: {hours.quantile(q):.1f}")
    rate = (hours > slow_hours).mean()
    print(f"share slower than {slow_hours:g}h: {rate:.1%}")
    if not 0.10 <= rate <= 0.90:
        print("WARNING: one class is under 10%. Consider --slow-hours with another value.")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--start", required=True, help="YYYY-MM-DD")
    p.add_argument("--end", required=True, help="YYYY-MM-DD")
    p.add_argument("--out", required=True, help="merged CSV path")
    p.add_argument("--step", type=int, default=1, help="take every Nth day (avoid multiples of 7)")
    p.add_argument("--raw-dir", default="data/raw")
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--retries", type=int, default=6)
    p.add_argument("--pause", type=float, default=1.0)
    p.add_argument("--slow-hours", type=float, default=72)
    a = p.parse_args(argv)

    if a.step % 7 == 0:
        print("WARNING: a step that is a multiple of 7 always lands on the same weekday.")
    days = days_in_range(date.fromisoformat(a.start), date.fromisoformat(a.end), a.step)
    token = os.environ.get("SOCRATA_APP_TOKEN")
    print(f"{len(days)} days to fetch; app token: {'yes' if token else 'no'}")

    raw_dir = Path(a.raw_dir)
    fetch = lambda d: fetch_day(d, token=token, timeout=a.timeout, retries=a.retries)  # noqa: E731
    try:
        _, _, failed = download_days(days, raw_dir, fetch, pause=a.pause)
    except KeyboardInterrupt:
        print("\nStopped. Progress is saved; run the same command again to resume.")
        return 130

    if failed:
        print(f"\n{len(failed)} day(s) failed: {[d.isoformat() for d in failed]}")
        print("Run the same command again to retry only those days. Nothing was merged.")
        return 1

    rows = merge_days(days, raw_dir, Path(a.out))
    print(f"\nMerged {rows} rows into {a.out}")
    if rows:
        print_summary(Path(a.out), a.slow_hours)
    return 0


if __name__ == "__main__":
    sys.exit(main())