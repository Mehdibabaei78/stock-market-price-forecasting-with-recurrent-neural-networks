"""Offline tests for metrics and baselines."""
import numpy as np
import pytest

from src.eval.metrics import (
    directional_accuracy, evaluate_returns, mae, price_from_return, rmse, skill_score,
)
from src.models.baselines import RidgeBaseline, predict_naive
from src.features.sequences import SplitData


def test_price_from_return():
    ref = np.array([100.0, 50.0])
    r = np.array([np.log(1.1), np.log(0.9)])
    np.testing.assert_allclose(price_from_return(ref, r), [110.0, 45.0])


def test_mae_rmse_known_values():
    actual = np.array([10.0, 12.0, 14.0])
    pred = np.array([11.0, 12.0, 12.0])
    assert mae(actual, pred) == pytest.approx(np.mean([1.0, 0.0, 2.0]))
    assert rmse(actual, pred) == pytest.approx(np.sqrt((1 + 0 + 4) / 3))


def test_skill_score():
    assert skill_score(2.0, 4.0) == pytest.approx(0.5)
    assert skill_score(4.0, 4.0) == pytest.approx(0.0)
    assert skill_score(6.0, 4.0) == pytest.approx(-0.5)


def test_directional_accuracy_and_always_up():
    r_true = np.array([0.01, -0.02, 0.03, 0.0, 0.01])
    r_pred = np.array([0.02, -0.01, -0.01, 0.05, 0.01])
    acc, up = directional_accuracy(r_true, r_pred)
    assert acc == pytest.approx(3 / 5)  # days 0,1,4 correct; 2 wrong; 3 flat misclassified
    assert up == pytest.approx(3 / 5)   # strictly positive days


def test_evaluate_returns_naive_has_zero_skill():
    ref = np.array([100.0, 200.0, 150.0])
    r_true = np.array([0.05, -0.03, 0.02])
    m = evaluate_returns(r_true, np.zeros(3), ref, rmse_threshold=5.0)
    actual = ref * np.exp(r_true)
    assert m.rmse_dollars == pytest.approx(rmse(actual, ref))
    assert m.naive_rmse_dollars == pytest.approx(m.rmse_dollars)
    assert m.skill == pytest.approx(0.0)
    assert m.rmse_pct_mean_close == pytest.approx(100 * m.rmse_dollars / actual.mean())
    assert m.rmse_under_5 == (m.rmse_dollars < 5.0)
    assert m.always_up_rate == pytest.approx(2 / 3)


def test_evaluate_returns_perfect_prediction():
    ref = np.array([100.0, 120.0])
    r_true = np.array([0.1, -0.05])
    m = evaluate_returns(r_true, r_true, ref)
    assert m.rmse_dollars == pytest.approx(0.0)
    assert m.mae_dollars == pytest.approx(0.0)
    assert m.skill == pytest.approx(1.0)
    assert m.directional_accuracy == pytest.approx(1.0)
    assert m.rmse_under_5 is True


def _tiny_split(n=12, f=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4, f)).astype(np.float32)
    y_raw = rng.normal(size=n)
    return SplitData(
        X=X, y=y_raw.astype(np.float32), y_raw=y_raw,
        target_date=np.arange(n).astype("datetime64[D]"),
        ref_close=rng.uniform(50, 200, n), ticker=np.array(["A"] * n, dtype=object),
        feature_cols=[f"f{i}" for i in range(f)],
    )


def test_naive_baseline_is_zero_return():
    d = _tiny_split()
    assert np.all(predict_naive(d) == 0.0)


def test_ridge_fits_and_predicts_shape():
    train, test = _tiny_split(30, seed=1), _tiny_split(8, seed=2)
    model = RidgeBaseline(alpha=1.0).fit(train)
    pred = model.predict_returns(test)
    assert pred.shape == (8,)
    assert np.isfinite(pred).all()
    # In-sample fit on train is better than predicting zero.
    train_pred = model.predict_returns(train)
    assert rmse(train.y_raw, train_pred) < rmse(train.y_raw, np.zeros_like(train.y_raw))
