"""Scaling, sequence windows and split datasets.

Rules:
- Scalers are fitted on training rows only (features on days t in train,
  targets with target_date in train). Validation and test data never enter fit.
- A sequence for target date t+1 is the window of feature rows
  [t-L+1 .. t], ending at day t. Its reference close is close_t, so
  predicted price = close_t * exp(r_hat).
- Sequences never cross tickers.
- Split membership is decided by the target date. Earlier rows may be inputs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.data.split import SPLIT_NAMES, assign_split

SPLIT_KEYS = ("X", "y", "target_date", "ref_close", "ticker")


@dataclass
class SplitData:
    X: np.ndarray            # (N, L, F) scaled features
    y: np.ndarray            # (N,) scaled target return
    y_raw: np.ndarray        # (N,) raw next-day log return
    target_date: np.ndarray  # (N,) datetime64
    ref_close: np.ndarray    # (N,) close_t in dollars
    ticker: np.ndarray       # (N,) str
    feature_cols: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.y)

    def subset(self, mask: np.ndarray) -> "SplitData":
        return SplitData(
            X=self.X[mask], y=self.y[mask], y_raw=self.y_raw[mask],
            target_date=self.target_date[mask], ref_close=self.ref_close[mask],
            ticker=self.ticker[mask], feature_cols=self.feature_cols,
        )


def fit_scalers(
    features_by_ticker: dict[str, pd.DataFrame],
    feature_cols: list[str],
    train_end: str,
) -> tuple[StandardScaler, StandardScaler]:
    """Fit feature and target scalers on train rows only."""
    train_end_ts = pd.Timestamp(train_end)
    feat_rows, tgt_rows = [], []
    for df in features_by_ticker.values():
        valid = df[feature_cols].notna().all(axis=1)
        in_train_day = df["date"] <= train_end_ts
        feat_rows.append(df.loc[valid & in_train_day, feature_cols].to_numpy(dtype=np.float64))
        in_train_tgt = df["target_date"].notna() & (df["target_date"] <= train_end_ts)
        tgt_rows.append(df.loc[valid & in_train_tgt, "target_return"].to_numpy(dtype=np.float64))
    X_train = np.concatenate(feat_rows, axis=0)
    y_train = np.concatenate(tgt_rows, axis=0)
    if len(X_train) == 0 or len(y_train) == 0:
        raise ValueError("No training rows to fit scalers")
    f_scaler = StandardScaler().fit(X_train)
    t_scaler = StandardScaler().fit(y_train.reshape(-1, 1))
    return f_scaler, t_scaler


def save_scalers(feature_scaler: StandardScaler, target_scaler: StandardScaler,
                 feature_cols: list[str], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(feature_scaler, out_dir / "feature_scaler.joblib")
    joblib.dump(target_scaler, out_dir / "target_scaler.joblib")
    pd.Series(feature_cols, name="feature").to_csv(out_dir / "feature_cols.csv", index=False)


def load_scalers(scaler_dir: Path) -> tuple[StandardScaler, StandardScaler, list[str]]:
    f_scaler = joblib.load(Path(scaler_dir) / "feature_scaler.joblib")
    t_scaler = joblib.load(Path(scaler_dir) / "target_scaler.joblib")
    cols = pd.read_csv(Path(scaler_dir) / "feature_cols.csv")["feature"].tolist()
    return f_scaler, t_scaler, cols


def make_sequences(
    df: pd.DataFrame,
    feature_cols: list[str],
    seq_len: int,
    feature_scaler: StandardScaler,
    target_scaler: StandardScaler,
) -> dict[str, np.ndarray]:
    """Build all sequence windows for one ticker.

    Rows with any NaN feature are dropped (warm-up). The window is contiguous
    in trading days. Only the window and the target look at different days:
    the window ends at t, the target is the return to t+1.
    """
    valid = df[feature_cols + ["target_return", "target_date", "close"]].notna().all(axis=1)
    d = df.loc[valid].reset_index(drop=True)
    n = len(d)
    if n <= seq_len:
        empty_f = np.empty((0, seq_len, len(feature_cols)), dtype=np.float32)
        return {
            "X": empty_f, "y": np.empty(0, dtype=np.float32),
            "y_raw": np.empty(0, dtype=np.float64),
            "target_date": np.empty(0, dtype="datetime64[ns]"),
            "ref_close": np.empty(0, dtype=np.float64),
            "ticker": np.empty(0, dtype=object),
        }

    X_scaled = feature_scaler.transform(d[feature_cols].to_numpy(dtype=np.float64))
    X_scaled = X_scaled.astype(np.float32)
    y_scaled = target_scaler.transform(
        d["target_return"].to_numpy(dtype=np.float64).reshape(-1, 1)
    ).ravel().astype(np.float32)

    # Window ending at row i predicts the target attached to row i (the next day's return).
    # Row i has features of day t and target of day t+1.
    idx = np.arange(seq_len - 1, n)
    X = np.stack([X_scaled[i - seq_len + 1: i + 1] for i in idx], axis=0)
    return {
        "X": X,
        "y": y_scaled[idx],
        "y_raw": d["target_return"].to_numpy(dtype=np.float64)[idx],
        "target_date": pd.to_datetime(d["target_date"]).to_numpy()[idx],
        "ref_close": d["close"].to_numpy(dtype=np.float64)[idx],
        "ticker": np.full(len(idx), str(d["ticker"].iloc[0]), dtype=object),
    }


def _concat(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    if not parts:
        return {}
    out = {}
    for k in ("X", "y", "y_raw", "target_date", "ref_close", "ticker"):
        out[k] = np.concatenate([p[k] for p in parts], axis=0)
    return out


def build_datasets(
    features_by_ticker: dict[str, pd.DataFrame],
    feature_cols: list[str],
    seq_len: int,
    splits: dict,
    feature_scaler: StandardScaler,
    target_scaler: StandardScaler,
) -> dict[str, SplitData]:
    """Return {'train','val','test'} SplitData for all tickers, sorted by date."""
    parts: dict[str, list[dict[str, np.ndarray]]] = {s: [] for s in SPLIT_NAMES}
    for ticker in sorted(features_by_ticker):
        seq = make_sequences(
            features_by_ticker[ticker], feature_cols, seq_len, feature_scaler, target_scaler
        )
        if len(seq["y"]) == 0:
            continue
        labels = assign_split(pd.Series(seq["target_date"]), splits)
        for s in SPLIT_NAMES:
            mask = labels == s
            if mask.any():
                parts[s].append({k: v[mask] for k, v in seq.items()})

    out: dict[str, SplitData] = {}
    for s in SPLIT_NAMES:
        if not parts[s]:
            out[s] = SplitData(
                X=np.empty((0, seq_len, len(feature_cols)), dtype=np.float32),
                y=np.empty(0, dtype=np.float32), y_raw=np.empty(0),
                target_date=np.empty(0, dtype="datetime64[ns]"),
                ref_close=np.empty(0), ticker=np.empty(0, dtype=object),
                feature_cols=list(feature_cols),
            )
            continue
        c = _concat(parts[s])
        # Stable sort by (date, ticker) so order is deterministic; no shuffling across splits.
        order = np.lexsort((c["ticker"], c["target_date"]))
        out[s] = SplitData(
            X=c["X"][order], y=c["y"][order], y_raw=c["y_raw"][order],
            target_date=c["target_date"][order], ref_close=c["ref_close"][order],
            ticker=c["ticker"][order], feature_cols=list(feature_cols),
        )
    return out


def common_target_dates(datasets_by_len: dict[int, dict[str, SplitData]]) -> dict[str, np.ndarray]:
    """Target dates that exist for every sequence length, per split."""
    common: dict[str, set] = {}
    for s in SPLIT_NAMES:
        sets = [set(np.asarray(d[s].target_date, dtype="datetime64[ns]").tolist())
                for d in datasets_by_len.values()]
        common[s] = set.intersection(*sets) if sets else set()
    return {s: np.array(sorted(v), dtype="datetime64[ns]") for s, v in common.items()}


def restrict_to_dates(data: SplitData, allowed_dates: np.ndarray) -> SplitData:
    td = np.asarray(data.target_date, dtype="datetime64[ns]")
    allowed = np.asarray(allowed_dates, dtype="datetime64[ns]")
    mask = np.isin(td, allowed)
    return data.subset(mask)
