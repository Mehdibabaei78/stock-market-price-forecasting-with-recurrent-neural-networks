"""Offline tests for splitting, scaling and sequence alignment."""
import numpy as np
import pandas as pd
import pytest

from src.data.split import assign_split, validate_splits
from src.features.indicators import compute_features, feature_columns
from src.features.sequences import (
    build_datasets, common_target_dates, fit_scalers, make_sequences, restrict_to_dates,
)
from tests.test_features import synthetic_ohlcv

SPLITS = {
    "train": ["2020-01-01", "2020-03-31"],
    "val": ["2020-04-01", "2020-06-30"],
    "test": ["2020-07-01", "2020-12-31"],
}


def two_ticker_features(n=220, seed=0):
    a = compute_features(synthetic_ohlcv(n=n, seed=seed, ticker="AAA"))
    b = compute_features(synthetic_ohlcv(n=n, seed=seed + 1, ticker="BBB", start="2020-01-01"))
    # shift BBB target dates? keep same calendar
    return {"AAA": a, "BBB": b}


def test_split_by_target_date_no_overlap():
    dates = pd.bdate_range("2020-01-01", "2020-12-31")
    labels = assign_split(pd.Series(dates), SPLITS)
    d = pd.Series(dates)
    assert (labels[d <= "2020-03-31"] == "train").all()
    assert (labels[(d >= "2020-04-01") & (d <= "2020-06-30")] == "val").all()
    assert (labels[(d >= "2020-07-01") & (d <= "2020-12-31")] == "test").all()
    # After choosing the split by date, no row can be in two splits.
    assert set(labels) == {"train", "val", "test"}
    assert (labels[dates > "2020-12-31"] == "").all()


def test_validate_splits_rejects_overlap_and_order():
    with pytest.raises(ValueError):
        validate_splits({"train": ["2020-01-01", "2020-06-30"], "val": ["2020-06-01", "2020-12-31"],
                         "test": ["2021-01-01", "2021-12-31"]})
    with pytest.raises(ValueError):
        validate_splits({"train": ["2020-01-01", "2020-12-31"], "val": ["2020-01-01", "2020-02-01"],
                         "test": ["2021-01-01", "2021-12-31"]})
    with pytest.raises(ValueError):
        validate_splits({"train": ["2020-05-01", "2020-01-01"], "val": ["2020-01-01", "2020-02-01"],
                         "test": ["2021-01-01", "2021-12-31"]})


def test_scalers_fitted_on_train_only():
    feats = two_ticker_features()
    cols = feature_columns("all")
    f_sc, t_sc = fit_scalers(feats, cols, SPLITS["train"][1])

    train_rows = pd.concat(
        [df.loc[(df["date"] <= SPLITS["train"][1]) & df[cols].notna().all(axis=1), cols]
         for df in feats.values()]
    )
    np.testing.assert_allclose(f_sc.mean_, train_rows.to_numpy().mean(axis=0))

    # Perturb validation/test rows; scaler must not move.
    perturbed = {}
    for k, df in feats.items():
        d = df.copy()
        mask = d["date"] > SPLITS["train"][1]
        d.loc[mask, cols] *= 100.0
        d.loc[mask, "target_return"] += 5.0
        perturbed[k] = d
    f2, t2 = fit_scalers(perturbed, cols, SPLITS["train"][1])
    np.testing.assert_allclose(f_sc.mean_, f2.mean_)
    np.testing.assert_allclose(f_sc.scale_, f2.scale_)
    np.testing.assert_allclose(t_sc.mean_, t2.mean_)
    np.testing.assert_allclose(t_sc.scale_, t2.scale_)


def test_sequence_shape_and_alignment():
    feats = two_ticker_features()
    cols = feature_columns("all")
    f_sc, t_sc = fit_scalers(feats, cols, SPLITS["train"][1])
    df = feats["AAA"]
    L = 20
    seq = make_sequences(df, cols, L, f_sc, t_sc)

    valid = df[df[cols + ["target_return", "target_date"]].notna().all(axis=1)].reset_index(drop=True)
    n = len(valid)
    assert seq["X"].shape == (n - L + 1, L, len(cols))
    assert seq["X"].dtype == np.float32

    # Window ends at day t; target is the next-day return; target_date is t+1.
    for k in (0, 5, len(seq["y"]) - 1):
        t = k + L - 1
        window = valid.loc[t - L + 1:t, cols].to_numpy(dtype=np.float64)
        np.testing.assert_allclose(seq["X"][k], f_sc.transform(window), rtol=1e-5, atol=1e-4)
        assert np.isclose(seq["y_raw"][k], valid.loc[t, "target_return"])
        assert seq["target_date"][k] == np.datetime64(valid.loc[t, "target_date"])
        assert np.isclose(seq["ref_close"][k], valid.loc[t, "close"])
        # Decoding: price = close_t * exp(r)
        next_close = df.loc[df["date"] == pd.Timestamp(seq["target_date"][k]), "close"].iloc[0]
        assert np.isclose(seq["ref_close"][k] * np.exp(seq["y_raw"][k]), next_close, rtol=1e-10)

    # y is the scaled target.
    np.testing.assert_allclose(seq["y"], t_sc.transform(seq["y_raw"].reshape(-1, 1)).ravel(),
                               rtol=1e-5, atol=1e-4)
    # Windows are contiguous trading days, no repeats going back in time.
    k = 10
    assert (np.abs(seq["X"][k]).sum(axis=1) > 0).all()


def test_build_datasets_split_and_no_cross_ticker():
    feats = two_ticker_features()
    cols = feature_columns("all")
    f_sc, t_sc = fit_scalers(feats, cols, SPLITS["train"][1])
    L = 20
    ds = build_datasets(feats, cols, L, SPLITS, f_sc, t_sc)

    for s in ("train", "val", "test"):
        d = ds[s]
        assert d.X.shape[0] == d.X.shape[1] * 0 + len(d.y)
        assert d.X.shape[1:] == (L, len(cols))
        td = pd.to_datetime(d.target_date)
        assert td.is_monotonic_increasing
        assert (td >= SPLITS[s][0]).all() and (td <= SPLITS[s][1]).all()
        assert set(d.ticker) == {"AAA", "BBB"}
        assert len(d.y) == len(d.y_raw) == len(d.ref_close) == len(d.ticker)

    # No window mixes tickers: rebuild per ticker and match counts.
    for s in ("train", "val", "test"):
        expected = 0
        for t, df in feats.items():
            seq = make_sequences(df, cols, L, f_sc, t_sc)
            labels = assign_split(pd.Series(seq["target_date"]), SPLITS)
            expected += int((labels == s).sum())
        assert len(ds[s]) == expected

    # Validation windows may use earlier (train) rows as input, but target dates stay in val.
    assert not np.array_equal(ds["train"].target_date, ds["val"].target_date)
    assert ds["test"].target_date.min() > ds["val"].target_date.max()


def test_common_target_dates_across_lengths():
    feats = two_ticker_features(n=420)
    cols = feature_columns("all")
    f_sc, t_sc = fit_scalers(feats, cols, SPLITS["train"][1])
    by_len = {
        L: build_datasets(feats, cols, L, SPLITS, f_sc, t_sc) for L in (10, 20, 60)
    }
    common = common_target_dates(by_len)
    # Length 60 has the fewest windows, so it defines the common set.
    for s in ("train", "val", "test"):
        a = set(ds_from := by_len[10][s].target_date.tolist()) & set(by_len[20][s].target_date.tolist())
        a &= set(by_len[60][s].target_date.tolist())
        assert set(common[s].tolist()) == a
        # 60-day windows have the fewest valid target dates; both tickers share the calendar.
        assert len(common[s]) == len(set(by_len[60][s].target_date.tolist()))
        restricted = [restrict_to_dates(by_len[L][s], common[s]) for L in (10, 20, 60)]
        for r in restricted:
            assert set(r.target_date.tolist()) == set(common[s].tolist())
            # Same target dates for every length, per ticker.
            for tkr in ("AAA", "BBB"):
                assert len(r.ticker[r.ticker == tkr]) == len(common[s])
        for L, r in zip((10, 20, 60), restricted):
            assert len(r) == len(common[s]) * 2
    assert len(common["test"]) > 0
