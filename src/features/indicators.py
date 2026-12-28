"""Scale-free, causal technical features (SPEC section 5).

Every feature at day t uses data up to and including day t only.
``compute_features`` also adds the target: the next-day log return
``log(close_{t+1} / close_t)`` and its date (``target_date``). The last row of
each ticker has no target.

Feature sets
------------
- ``returns_volume``: the return and volume features (ablation a)
- ``all``: every feature (ablation b)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_GROUPS: dict[str, list[str]] = {
    "returns_volume": ["ret_1", "vol_log_change", "vol_ratio"],
    "all": [
        "ret_1",                          # Returns
        "hl_range", "body",               # Candle
        "vol_log_change", "vol_ratio",    # Volume
        "close_sma5", "close_sma10", "close_sma20", "ema_ratio",  # Moving averages
        "mom_10", "rsi_14", "macd_hist_close",                     # Momentum
        "vol20",                          # Volatility
    ],
}
TARGET_COL = "target_return"


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's RSI. Returns values in [0, 100]; NaN until enough data."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss
    out = 100.0 - 100.0 / (1.0 + rs)
    out = out.where(avg_loss != 0, 100.0)
    out = out.where(~((avg_gain == 0) & (avg_loss == 0)), 50.0)
    return out


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute all features and the target for one ticker.

    ``df`` must be sorted by date with columns
    ``date, ticker, open, high, low, close, volume``.
    Only past/current rows are used for features; the target looks one row ahead.
    """
    df = df.sort_values("date").reset_index(drop=True).copy()
    close = df["close"].astype(float)
    open_ = df["open"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    volume = df["volume"].astype(float)

    out = df[["date", "ticker", "open", "high", "low", "close", "volume"]].copy()

    # Returns
    out["ret_1"] = np.log(close / close.shift(1))

    # Candle
    out["hl_range"] = (high - low) / close
    out["body"] = (close - open_) / open_

    # Volume (log1p keeps zero volume finite: log1p(0) = 0)
    log_vol = np.log1p(volume)
    out["vol_log_change"] = log_vol - log_vol.shift(1)
    out["vol_ratio"] = volume / volume.rolling(20, min_periods=20).mean()

    # Moving averages
    for w in (5, 10, 20):
        out[f"close_sma{w}"] = close / close.rolling(w, min_periods=w).mean() - 1.0
    ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    out["ema_ratio"] = ema12 / ema26 - 1.0

    # Momentum
    out["mom_10"] = close / close.shift(10) - 1.0
    out["rsi_14"] = rsi(close, 14)
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False, min_periods=9).mean()
    out["macd_hist_close"] = (macd - signal) / close

    # Volatility: 20-day std of 1-day log returns
    out["vol20"] = out["ret_1"].rolling(20, min_periods=20).std(ddof=1)

    # Target: next-day log return; known only on the next trading day.
    out[TARGET_COL] = np.log(close.shift(-1) / close)
    out["target_date"] = df["date"].shift(-1)
    return out


def feature_columns(feature_set: str = "all") -> list[str]:
    if feature_set not in FEATURE_GROUPS:
        raise KeyError(f"Unknown feature set '{feature_set}'. Options: {list(FEATURE_GROUPS)}")
    return list(FEATURE_GROUPS[feature_set])
