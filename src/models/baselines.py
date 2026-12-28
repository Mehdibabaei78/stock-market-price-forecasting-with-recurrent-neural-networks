"""Baselines: naive (next close = today's close) and Ridge on the same windows."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge

from src.features.sequences import SplitData


def predict_naive(data: SplitData) -> np.ndarray:
    """Naive forecast in raw log-return space: always r_hat = 0."""
    return np.zeros(len(data), dtype=np.float64)


class RidgeBaseline:
    """Ridge on flattened windows of scaled features, target = scaled return.

    Fitted on the training split only. ``predict_returns`` returns raw log returns.
    """

    def __init__(self, alpha: float = 1.0, target_scaler=None):
        self.alpha = float(alpha)
        self.target_scaler = target_scaler
        self.model: Ridge | None = None

    @staticmethod
    def _flatten(X: np.ndarray) -> np.ndarray:
        return np.asarray(X).reshape(len(X), -1).astype(np.float64)

    def fit(self, train: SplitData) -> "RidgeBaseline":
        self.model = Ridge(alpha=self.alpha).fit(self._flatten(train.X), train.y)
        return self

    def predict_scaled(self, data: SplitData) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("RidgeBaseline is not fitted")
        return self.model.predict(self._flatten(data.X))

    def predict_returns(self, data: SplitData) -> np.ndarray:
        y_scaled = self.predict_scaled(data).reshape(-1, 1)
        if self.target_scaler is None:
            return y_scaled.ravel()
        return self.target_scaler.inverse_transform(y_scaled).ravel()
