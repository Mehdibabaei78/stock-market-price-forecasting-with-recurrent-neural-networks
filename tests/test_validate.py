"""Offline tests for validation and the download cache."""
from pathlib import Path

import pandas as pd
import pytest

from src.data.download import cache_is_valid, cache_paths, sha256_file
from src.data.validate import business_day_gaps, check_ticker, passes, render_quality_report


def make_frame(dates, **cols):
    n = len(dates)
    base = {
        "date": pd.to_datetime(dates),
        "ticker": "TEST",
        "open": [100.0] * n,
        "high": [102.0] * n,
        "low": [98.0] * n,
        "close": [101.0] * n,
        "volume": [1_000_000] * n,
    }
    base.update(cols)
    return pd.DataFrame(base)


def test_clean_frame_passes():
    df = make_frame(pd.bdate_range("2020-01-01", periods=10))
    q = check_ticker(df, "TEST")
    assert passes(q)
    assert q.rows == 10
    assert q.missing_business_days == 0


def test_duplicate_and_unsorted_dates():
    dates = ["2020-01-03", "2020-01-02", "2020-01-02"]
    df = make_frame(dates)
    q = check_ticker(df, "TEST")
    assert q.duplicate_dates == 1
    assert q.unsorted_dates >= 1
    assert not passes(q)


def test_non_positive_price_and_ohlc_violation():
    dates = pd.bdate_range("2020-01-01", periods=3)
    df = make_frame(dates, low=[98.0, 105.0, -1.0])
    q = check_ticker(df, "TEST")
    assert q.ohlc_violations == 1
    assert q.non_positive_prices == 1
    assert not passes(q)


def test_tolerance_allows_tiny_rounding():
    dates = pd.bdate_range("2020-01-01", periods=2)
    df = make_frame(dates, low=[98.0, 100.0 + 1e-9])
    q = check_ticker(df, "TEST", tolerance=1e-6)
    assert q.ohlc_violations == 0
    assert passes(q)


def test_gap_detected_and_not_filled():
    dates = ["2020-01-02", "2020-01-03", "2020-01-08"]  # 2 missing business days
    df = make_frame(dates)
    q = check_ticker(df, "TEST")
    assert q.missing_business_days == 2
    assert len(q.gap_ranges) == 1
    assert q.rows == 3  # nothing was added
    assert passes(q)  # gaps are reported, not fatal


def test_business_day_gaps_single_holiday():
    dates = pd.Series(pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-06"]))
    gaps = business_day_gaps(dates)
    assert sum(g["missing_business_days"] for g in gaps) == 1
    assert gaps[0]["start"] == "2020-01-03"


def test_quality_report_markdown():
    df = make_frame(pd.bdate_range("2020-01-01", periods=4))
    report = render_quality_report([check_ticker(df, "TEST")])
    assert "# Data quality report" in report
    assert "| TEST | 4 |" in report
    assert "PASS" in report


def test_cache_checksum_detects_change(tmp_path: Path):
    csv_path, meta_path = cache_paths(tmp_path, "TEST", "2020-01-01", "2020-01-31")
    csv_path.write_text("a,b\n1,2\n", encoding="utf-8")
    assert not cache_is_valid(csv_path, meta_path)  # meta missing
    meta_path.write_text('{"sha256": "%s"}' % sha256_file(csv_path), encoding="utf-8")
    assert cache_is_valid(csv_path, meta_path)
    csv_path.write_text("a,b\n1,3\n", encoding="utf-8")
    assert not cache_is_valid(csv_path, meta_path)  # data changed under the cache
