"""Offline tests for features: formulas, causality (leakage) and groups."""
import numpy as np
import pandas as pd

from src.features.indicators import FEATURE_GROUPS, compute_features, feature_columns, rsi


def synthetic_ohlcv(n=150, seed=0, ticker="TEST", start="2020-01-01"):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    open_ = close * (1 + rng.normal(0, 0.003, n))
    high = np.maximum(open_, close) * (1 + rng.uniform(0.001, 0.01, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0.001, 0.01, n))
    volume = rng.integers(1_000_000, 5_000_000, n).astype(float)
    return pd.DataFrame({
        "date": dates, "ticker": ticker, "open": open_, "high": high,
        "low": low, "close": close, "volume": volume,
    })


def test_feature_sets_cover_all_columns():
    f = compute_features(synthetic_ohlcv())
    assert set(FEATURE_GROUPS["returns_volume"]).issubset(FEATURE_GROUPS["all"])
    for c in FEATURE_GROUPS["all"]:
        assert c in f.columns
    assert set(FEATURE_GROUPS["returns_volume"]) == {"ret_1", "vol_log_change", "vol_ratio"}
    assert feature_columns("all") == FEATURE_GROUPS["all"]
    assert len(feature_columns("all")) == 13


def test_target_is_next_day_log_return():
    df = synthetic_ohlcv()
    f = compute_features(df)
    expected = np.log(df["close"].iloc[1] / df["close"].iloc[0])
    assert np.isclose(f["target_return"].iloc[0], expected)
    assert f["target_date"].iloc[0] == df["date"].iloc[1]
    assert np.isnan(f["target_return"].iloc[-1])
    assert pd.isna(f["target_date"].iloc[-1])


def test_formulas():
    df = synthetic_ohlcv()
    f = compute_features(df)
    assert np.isclose(f["ret_1"].iloc[5], np.log(df["close"].iloc[5] / df["close"].iloc[4]))
    assert np.isclose(f["body"].iloc[5],
                      (df["close"].iloc[5] - df["open"].iloc[5]) / df["open"].iloc[5])
    assert np.isclose(f["hl_range"].iloc[5],
                      (df["high"].iloc[5] - df["low"].iloc[5]) / df["close"].iloc[5])
    assert np.isclose(f["vol_log_change"].iloc[5],
                      np.log1p(df["volume"].iloc[5]) - np.log1p(df["volume"].iloc[4]))
    assert np.isclose(f["vol_ratio"].iloc[25], df["volume"].iloc[25] / df["volume"].iloc[6:26].mean())
    sma10 = df["close"].iloc[16:26].mean()
    assert np.isclose(f["close_sma10"].iloc[25], df["close"].iloc[25] / sma10 - 1)
    assert np.isclose(f["mom_10"].iloc[25], df["close"].iloc[25] / df["close"].iloc[15] - 1)
    assert np.isclose(f["vol20"].iloc[25], f["ret_1"].iloc[6:26].std(ddof=1))
    close = df["close"]
    ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False, min_periods=9).mean()
    assert np.isclose(f["macd_hist_close"].iloc[60], (macd - signal).iloc[60] / close.iloc[60])
    assert np.isclose(f["ema_ratio"].iloc[60], (ema12 / ema26 - 1).iloc[60])


def test_rsi_bounds_and_edge_cases():
    rising = pd.Series(np.arange(1, 60, dtype=float))
    assert np.isclose(rsi(rising, 14).iloc[-1], 100.0)
    falling = pd.Series(np.arange(60, 1, -1, dtype=float))
    assert np.isclose(rsi(falling, 14).iloc[-1], 0.0)
    flat = pd.Series(np.ones(40))
    assert np.isclose(rsi(flat, 14).iloc[-1], 50.0)
    f = compute_features(synthetic_ohlcv())
    valid = f["rsi_14"].dropna()
    assert ((valid >= 0) & (valid <= 100)).all()


def test_warmup_is_nan_then_valid():
    f = compute_features(synthetic_ohlcv(n=80))
    cols = feature_columns("all")
    first_valid = f[cols].notna().all(axis=1).idxmax()
    assert first_valid > 0  # warm-up rows have NaN
    assert f.loc[first_valid, cols].notna().all()
    assert f.loc[first_valid:, cols].notna().all().all()


def test_no_lookahead_changing_future_leaves_past_unchanged():
    """SPEC leakage test: change data after day t; features for day t must not change."""
    df = synthetic_ohlcv(n=150, seed=1)
    t = 100
    base = compute_features(df)
    changed = df.copy()
    rng = np.random.default_rng(7)
    changed.loc[t + 1:, "close"] *= np.exp(rng.normal(0, 0.2, len(changed) - t - 1))
    changed.loc[t + 1:, ["open", "high", "low"]] *= 1.5
    changed.loc[t + 1:, "volume"] *= 3.0
    pert = compute_features(changed)

    cols = feature_columns("all")
    pd.testing.assert_frame_equal(base.loc[:t, cols], pert.loc[:t, cols])
    # And the target at t is the only row that uses day t+1.
    assert not np.isclose(base.loc[t, "target_return"], pert.loc[t, "target_return"])
    # The input window ending at t is identical.
    L = 20
    np.testing.assert_array_equal(
        base.loc[t - L + 1:t, cols].to_numpy(), pert.loc[t - L + 1:t, cols].to_numpy()
    )


def test_zero_volume_stays_finite():
    df = synthetic_ohlcv(n=60)
    df.loc[30, "volume"] = 0.0
    f = compute_features(df)
    assert np.isfinite(f["vol_log_change"].iloc[30])
    assert np.isfinite(f["vol_ratio"].iloc[30])
