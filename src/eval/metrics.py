"""Evaluation metrics (SPEC section 7).

All dollar errors compare predicted prices with actual next-day closes.
Predicted price = close_t * exp(r_hat), where close_t is the reference close
of the input window. The naive baseline predicts r_hat = 0 (price = close_t).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


def price_from_return(ref_close: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Predicted next-day price from the reference close and a log return."""
    return np.asarray(ref_close, dtype=np.float64) * np.exp(np.asarray(r, dtype=np.float64))


def actual_price_from_return(ref_close: np.ndarray, r_true: np.ndarray) -> np.ndarray:
    return price_from_return(ref_close, r_true)


def mae(actual: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(pred))))


def rmse(actual: np.ndarray, pred: np.ndarray) -> float:
    d = np.asarray(actual, dtype=np.float64) - np.asarray(pred, dtype=np.float64)
    return float(np.sqrt(np.mean(d * d)))


def skill_score(model_rmse: float, naive_rmse: float) -> float:
    """1 - model RMSE / naive RMSE. > 0 means better than naive."""
    if naive_rmse == 0:
        return 0.0
    return float(1.0 - model_rmse / naive_rmse)


def directional_accuracy(r_true: np.ndarray, r_pred: np.ndarray) -> tuple[float, float]:
    """Return (directional accuracy, always-up rate) on the same days.

    Up means strictly positive return. Flat days count as not-up and never match.
    """
    r_true = np.asarray(r_true, dtype=np.float64)
    r_pred = np.asarray(r_pred, dtype=np.float64)
    if len(r_true) == 0:
        return float("nan"), float("nan")
    direction = np.sign(r_true) == np.sign(r_pred)
    up = r_true > 0
    return float(direction.mean()), float(up.mean())


@dataclass
class Metrics:
    n: int
    mae_dollars: float
    rmse_dollars: float
    mean_close: float
    rmse_pct_mean_close: float
    naive_rmse_dollars: float
    skill: float
    directional_accuracy: float
    always_up_rate: float
    rmse_under_5: bool
    rmse_threshold: float = 5.0

    def as_dict(self) -> dict:
        return asdict(self)


def evaluate_returns(
    r_true: np.ndarray,
    r_pred: np.ndarray,
    ref_close: np.ndarray,
    rmse_threshold: float = 5.0,
) -> Metrics:
    """Full metric set from returns and the reference close (close_t)."""
    ref = np.asarray(ref_close, dtype=np.float64)
    actual = actual_price_from_return(ref, r_true)
    pred = price_from_return(ref, r_pred)
    naive = ref  # r_hat = 0
    e_rmse = rmse(actual, pred)
    naive_rmse = rmse(actual, naive)
    mean_close = float(np.mean(actual))
    dir_acc, up_rate = directional_accuracy(r_true, r_pred)
    return Metrics(
        n=int(len(actual)),
        mae_dollars=mae(actual, pred),
        rmse_dollars=e_rmse,
        mean_close=mean_close,
        rmse_pct_mean_close=float(100.0 * e_rmse / mean_close) if mean_close else float("nan"),
        naive_rmse_dollars=naive_rmse,
        skill=skill_score(e_rmse, naive_rmse),
        directional_accuracy=dir_acc,
        always_up_rate=up_rate,
        rmse_under_5=bool(e_rmse < rmse_threshold),
        rmse_threshold=float(rmse_threshold),
    )
