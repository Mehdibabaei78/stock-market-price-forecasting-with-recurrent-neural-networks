"""Volatility sensitivity on test (SPEC section 7).

1. Regimes: low / medium / high volatility, using the 20-day volatility known
   at day t (feature ``vol20``). Tercile limits (1/3 and 2/3 quantiles) are
   computed on the training period only.
2. Metrics per regime and model.
3. Stress test: scale or add noise to input returns, recompute the dependent
   features from the shocked price path, rebuild windows, and measure how
   predictions change against the unshocked predictions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.eval.metrics import evaluate_returns
from src.features.indicators import compute_features, feature_columns
from src.features.sequences import SplitData, make_sequences
from src.models.baselines import predict_naive
from src.models.recurrent import ModelConfig, build_model
from src.train.checkpoint import load_checkpoint
from src.train.final_train import model_dir
from src.train.trainer import predict_scaled

REGIMES = ("low", "medium", "high")


def train_vol_terciles(features_by_ticker: dict, train_end: str) -> tuple[float, float]:
    """1/3 and 2/3 quantiles of day-t vol20 over train days (all tickers pooled)."""
    vals = []
    for df in features_by_ticker.values():
        m = df["date"] <= pd.Timestamp(train_end)
        vals.append(df.loc[m, "vol20"].dropna().to_numpy())
    v = np.concatenate(vals)
    q1, q2 = np.quantile(v, [1 / 3, 2 / 3])
    return float(q1), float(q2)


def vol20_at_t(features_by_ticker: dict, cols: list[str]) -> pd.DataFrame:
    """Lookup (ticker, target_date) -> vol20 of day t for every valid feature row."""
    parts = []
    for ticker, df in features_by_ticker.items():
        valid = df[cols + ["target_return", "target_date", "vol20"]].notna().all(axis=1)
        d = df.loc[valid, ["date", "target_date", "vol20"]].copy()
        d["ticker"] = ticker
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def assign_regimes(data: SplitData, vol_lookup: pd.DataFrame, q1: float, q2: float) -> np.ndarray:
    key = pd.DataFrame({"ticker": data.ticker, "target_date": pd.to_datetime(data.target_date)})
    merged = key.merge(vol_lookup, on=["ticker", "target_date"], how="left", validate="m:1")
    v = merged["vol20"].to_numpy()
    if np.isnan(v).any():
        raise ValueError("Missing day-t volatility for some test samples")
    regime = np.full(len(v), "medium", dtype=object)
    regime[v <= q1] = "low"
    regime[v > q2] = "high"
    return regime


def regime_metrics(
    preds: dict,
    features_by_ticker: dict,
    cols: list[str],
    train_end: str,
    rmse_threshold: float,
) -> tuple[pd.DataFrame, tuple[float, float]]:
    q1, q2 = train_vol_terciles(features_by_ticker, train_end)
    lookup = vol20_at_t(features_by_ticker, cols)
    data = next(iter(preds.values()))["data"]
    regime = assign_regimes(data, lookup, q1, q2)
    tickers = sorted(set(data.ticker))

    rows = []

    def add(model_name: str, seed: int, pred: np.ndarray):
        for reg in REGIMES + ("all",):
            rmask = np.ones(len(data), dtype=bool) if reg == "all" else regime == reg
            for t in tickers + ["ALL"]:
                m = rmask if t == "ALL" else rmask & (data.ticker == t)
                if m.sum() == 0:
                    continue
                met = evaluate_returns(data.y_raw[m], pred[m], data.ref_close[m], rmse_threshold)
                rows.append({"model": model_name, "seed": seed, "regime": reg, "ticker": t,
                             **met.as_dict()})

    add("naive", -1, predict_naive(data))
    for (model_name, seed), p in preds.items():
        add(model_name, seed, p["pred"])
    df = pd.DataFrame(rows)
    df["vol_q1_train"] = q1
    df["vol_q2_train"] = q2
    return df, (q1, q2)


def render_regime_md(df: pd.DataFrame, terciles: tuple[float, float]) -> str:
    q1, q2 = terciles
    agg = (
        df.groupby(["model", "regime", "ticker"], as_index=False)
        .agg(n=("n", "first"), rmse=("rmse_dollars", "mean"), mae=("mae_dollars", "mean"),
             rmse_pct=("rmse_pct_mean_close", "mean"), skill=("skill", "mean"),
             dir_acc=("directional_accuracy", "mean"), up=("always_up_rate", "mean"),
             naive_rmse=("naive_rmse_dollars", "first"))
    )
    lines = [
        "## Volatility regimes (test)",
        "",
        f"Tercile limits from train `vol20`: q1 = {q1:.5f}, q2 = {q2:.5f} "
        f"(daily log-return std). Low: vol20 <= q1; high: vol20 > q2; medium: between. "
        f"Metrics averaged over seeds; values are pooled across tickers (`ticker = ALL`); "
        f"per-ticker rows are in `reports/volatility_regimes.csv`.",
        "",
        "| Model | Regime | N | MAE $ | RMSE $ | RMSE % mean close | Skill | Dir acc | Always-up | Naive RMSE $ |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    pooled = agg[agg["ticker"] == "ALL"]
    for reg in REGIMES + ("all",):
        for model in ("naive", "rnn", "lstm"):
            r = pooled[(pooled["model"] == model) & (pooled["regime"] == reg)]
            if r.empty:
                continue
            r = r.iloc[0]
            lines.append(
                f"| {model} | {reg} | {int(r['n'])} | {r['mae']:.3f} | {r['rmse']:.3f} | "
                f"{r['rmse_pct']:.2f}% | {r['skill']:+.4f} | {r['dir_acc']:.3f} | "
                f"{r['up']:.3f} | {r['naive_rmse']:.3f} |"
            )
    lines.append("")
    return "\n".join(lines)


# ----------------------------- stress test -----------------------------
def _shock_features(df: pd.DataFrame, test_start: str, scenario: dict, seed: int) -> pd.DataFrame:
    """Apply a shock to the daily returns from ``test_start`` onward and recompute features.

    The shock is a cumulative log-return perturbation ``s_t`` applied to OHLC
    prices as ``price_t * exp(s_t)`` from the test start onward (earlier rows are
    unchanged, so train history and pre-test windows stay intact). Features that
    depend on close (returns, moving averages, momentum, RSI, MACD, volatility)
    and the next-day target are then recomputed with the standard pipeline.
    Scale-free candle features stay unchanged because OHLC are scaled together.
    """
    rng = np.random.default_rng(seed)
    df = df.sort_values("date").reset_index(drop=True)
    ret = np.log(df["close"] / df["close"].shift(1)).fillna(0.0).to_numpy()
    test_mask = (df["date"] >= pd.Timestamp(test_start)).to_numpy()
    delta = np.zeros(len(df))
    if scenario["kind"] == "scale":
        delta[test_mask] = (scenario["factor"] - 1.0) * ret[test_mask]
    elif scenario["kind"] == "noise":
        delta[test_mask] = rng.normal(0.0, scenario["sigma"], int(test_mask.sum()))
    else:
        raise ValueError(scenario["kind"])
    cum = np.cumsum(delta)
    factor = np.exp(cum)
    shocked = df.copy()
    for c in ("open", "high", "low", "close"):
        shocked[c] = shocked[c] * factor
    return compute_features(shocked)


def stress_scenarios() -> list[dict]:
    return [
        {"name": "scale_x1.5", "kind": "scale", "factor": 1.5},
        {"name": "scale_x2.0", "kind": "scale", "factor": 2.0},
        {"name": "scale_x0.5", "kind": "scale", "factor": 0.5},
        {"name": "noise_sigma_0.01", "kind": "noise", "sigma": 0.01},
        {"name": "noise_sigma_0.02", "kind": "noise", "sigma": 0.02},
    ]


def _shocked_test_data(
    features_by_ticker: dict,
    cols: list[str],
    seq_len: int,
    f_sc,
    t_sc,
    test_dates: np.ndarray,
    scenario: dict,
    seed: int,
) -> SplitData:
    test_start = str(pd.Timestamp(pd.Series(test_dates).min()).date())
    parts = []
    for ticker in sorted(features_by_ticker):
        shocked = _shock_features(features_by_ticker[ticker], test_start, scenario, seed)
        seq = make_sequences(shocked, cols, seq_len, f_sc, t_sc)
        allowed = np.asarray(test_dates, dtype="datetime64[ns]")
        mask = np.isin(seq["target_date"], allowed)
        parts.append({k: v[mask] for k, v in seq.items()})
    c = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    order = np.lexsort((np.asarray(c["ticker"], dtype=str), c["target_date"]))
    return SplitData(
        X=c["X"][order], y=c["y"][order], y_raw=c["y_raw"][order],
        target_date=c["target_date"][order], ref_close=c["ref_close"][order],
        ticker=c["ticker"][order], feature_cols=list(cols),
    )


def stress_test(
    features_by_ticker: dict,
    final: dict,
    scalers: dict,
    preds: dict,
    cfg: dict,
    device: str = "auto",
) -> pd.DataFrame:
    """Measure prediction change under shocked input returns."""
    f_sc, t_sc, cols = scalers["feature_scaler"], scalers["target_scaler"], scalers["cols"]
    data0 = next(iter(preds.values()))["data"]
    test_dates = data0.target_date
    rmse_threshold = float(cfg.get("evaluation", {}).get("rmse_threshold_dollars", 5.0))
    rows = []
    scenarios = stress_scenarios()
    seeds = [int(s) for s in final["retrain_seeds"]]

    # Cache shocked datasets per (model, scenario).
    for model_type, spec in final["models"].items():
        L = int(spec["seq_len"])
        d = model_dir(model_type, L)
        for scenario in scenarios:
            # Average over the 5 saved models; shock noise seeded independently of model seed.
            delta_r, delta_p, rmse_s, skill_s, mae_s = [], [], [], [], []
            for seed in seeds:
                model, _ = load_checkpoint(d / f"seed{seed}.pt")
                shocked = _shocked_test_data(
                    features_by_ticker, cols, L, f_sc, t_sc, test_dates, scenario,
                    seed=1000 + seed,
                )
                # Keep the same sample order as the unshocked test data.
                key0 = pd.MultiIndex.from_arrays([data0.ticker, pd.to_datetime(data0.target_date)])
                keys = pd.MultiIndex.from_arrays([shocked.ticker, pd.to_datetime(shocked.target_date)])
                shocked = shocked.subset(np.array([keys.get_loc(k) for k in key0]))
                pred_s = t_sc.inverse_transform(
                    predict_scaled(model, shocked, device=device).reshape(-1, 1)
                ).ravel()
                base = preds[(model_type, seed)]["pred"]
                delta_r.append(float(np.mean(np.abs(pred_s - base))))
                delta_p.append(float(np.mean(np.abs(
                    shocked.ref_close * np.exp(pred_s) - data0.ref_close * np.exp(base)))))
                met = evaluate_returns(shocked.y_raw, pred_s, shocked.ref_close, rmse_threshold)
                rmse_s.append(float(met.rmse_dollars))
                skill_s.append(float(met.skill))
                mae_s.append(float(met.mae_dollars))
            rows.append({
                "model": model_type, "seq_len": L, "scenario": scenario["name"],
                "mean_abs_change_return_bps": 1e4 * float(np.mean(delta_r)),
                "std_abs_change_return_bps": 1e4 * float(np.std(delta_r, ddof=1)),
                "mean_abs_change_price_usd": float(np.mean(delta_p)),
                "shocked_rmse_usd_mean": float(np.mean(rmse_s)),
                "shocked_mae_usd_mean": float(np.mean(mae_s)),
                "shocked_skill_mean": float(np.mean(skill_s)),
            })
    return pd.DataFrame(rows)


def render_stress_md(df: pd.DataFrame) -> str:
    lines = [
        "## Stress test: shocked input returns",
        "",
        "From the first test date on, the daily return path is perturbed "
        "(`scale`: each day's log return multiplied by a factor; `noise`: Gaussian noise "
        "added to each day's log return), OHLC prices are recomputed as "
        "`price_t * exp(cumulative shock)` and all close-dependent features and targets are "
        "recomputed. Windows are rebuilt and predictions compared with the unshocked "
        "predictions (mean over 5 seeds). Change in predicted return is in basis points.",
        "",
        "| Model | Scenario | Mean |d r_hat| (bps) | Mean |d price| $ | Shocked RMSE $ | Shocked skill |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| {r['model']} | {r['scenario']} | {r['mean_abs_change_return_bps']:.2f} | "
            f"{r['mean_abs_change_price_usd']:.3f} | {r['shocked_rmse_usd_mean']:.3f} | "
            f"{r['shocked_skill_mean']:+.4f} |"
        )
    lines.append("")
    return "\n".join(lines)
