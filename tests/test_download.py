"""Tests for scripts/download_data.py resume logic. No network is used."""

import importlib.util
from datetime import date
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "download_data.py"
_spec = importlib.util.spec_from_file_location("download_data", _SCRIPT)
dl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dl)

HEADER = "created_date,closed_date,agency\n"


def make_fetch(calls, fail_on=()):
    def fetch(day):
        calls.append(day)
        if day in fail_on:
            raise RuntimeError("boom")
        return HEADER + f"{day}T01:00:00,{day}T05:00:00,NYPD\n"

    return fetch


def test_days_in_range_step():
    days = dl.days_in_range(date(2026, 1, 1), date(2026, 1, 13), step=6)
    assert days == [date(2026, 1, 1), date(2026, 1, 7), date(2026, 1, 13)]


def test_days_in_range_bad_step():
    with pytest.raises(ValueError):
        dl.days_in_range(date(2026, 1, 1), date(2026, 1, 2), step=0)


def test_second_run_skips_saved_days(tmp_path):
    days = dl.days_in_range(date(2026, 1, 1), date(2026, 1, 3))
    calls = []
    dl.download_days(days, tmp_path, make_fetch(calls), pause=0, sleep=lambda s: None)
    assert len(calls) == 3
    calls.clear()
    downloaded, skipped, failed = dl.download_days(
        days, tmp_path, make_fetch(calls), pause=0, sleep=lambda s: None
    )
    assert calls == [] and len(skipped) == 3 and not downloaded and not failed


def test_failed_day_is_retried_next_run_only(tmp_path):
    days = dl.days_in_range(date(2026, 1, 1), date(2026, 1, 3))
    bad = date(2026, 1, 2)
    calls = []
    _, _, failed = dl.download_days(
        days, tmp_path, make_fetch(calls, fail_on={bad}), pause=0, sleep=lambda s: None
    )
    assert failed == [bad]
    assert not (tmp_path / "2026-01-02.csv").exists()
    calls.clear()
    dl.download_days(days, tmp_path, make_fetch(calls), pause=0, sleep=lambda s: None)
    assert calls == [bad]


def test_merge_writes_header_once(tmp_path):
    days = dl.days_in_range(date(2026, 1, 1), date(2026, 1, 3))
    dl.download_days(days, tmp_path, make_fetch([]), pause=0, sleep=lambda s: None)
    out = tmp_path / "merged.csv"
    rows = dl.merge_days(days, tmp_path, out)
    lines = out.read_text(encoding="utf-8").splitlines()
    assert rows == 3
    assert lines[0] == "created_date,closed_date,agency"
    assert sum(1 for line in lines if line.startswith("created_date")) == 1


def test_merge_skips_empty_day_files(tmp_path):
    (tmp_path / "2026-01-01.csv").write_text("", encoding="utf-8")
    (tmp_path / "2026-01-02.csv").write_text(HEADER + "a,b,c\n", encoding="utf-8")
    days = [date(2026, 1, 1), date(2026, 1, 2)]
    assert dl.merge_days(days, tmp_path, tmp_path / "m.csv") == 1
