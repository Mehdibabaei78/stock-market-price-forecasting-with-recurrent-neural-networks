"""Baseline validation table (T3): naive and Ridge on the same windows.

Run: python -m src.eval.baseline_table --config configs/default.yaml
Writes reports/baseline_validation.md.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.features.indicators import FEATURE_GROUPS
from src.features.prepare import load_processed_features
from src.features.sequences import build_datasets, common_target_dates, load_scalers, restrict_to_dates
from src.models.baselines import RidgeBaseline, predict_naive
from src.eval.metrics import evaluate_returns
from src.utils.config import PROJECT_ROOT, apply_overrides, load_config, resolve_path


def baseline_validation(cfg: dict, split: str = "val") -> pd.DataFrame:
    feats = load_processed_features(cfg)
    seq_len = int(cfg.get("seq_len", 20))
    alpha = float(cfg.get("baselines", {}).get("ridge_alpha", 1.0))
    rows = []
    for fset in FEATURE_GROUPS:
        f_sc, t_sc, cols = load_scalers(resolve_path(f"artifacts/scalers/{fset}"))
        ds = build_datasets(feats, cols, seq_len, cfg["splits"], f_sc, t_sc)
        train, test_split = ds["train"], ds[split]
        naive_r = predict_naive(test_split)
        ridge = RidgeBaseline(alpha=alpha, target_scaler=t_sc).fit(train)
        ridge_r = ridge.predict_returns(test_split)

        for ticker in sorted(set(test_split.ticker)):
            mask = test_split.ticker == ticker
            for model_name, pred in (("naive", naive_r), ("ridge", ridge_r)):
                m = evaluate_returns(
                    test_split.y_raw[mask], pred[mask], test_split.ref_close[mask]
                )
                rows.append({
                    "feature_set": fset, "seq_len": seq_len, "split": split,
                    "ticker": ticker, "model": model_name, **m.as_dict(),
                })
    return pd.DataFrame(rows)


def render_table(df: pd.DataFrame) -> str:
    lines = [
        "# Baseline validation table (T3)",
        "",
        f"Split: `{df['split'].iloc[0]}` (target dates in the validation period), "
        f"sequence length {df['seq_len'].iloc[0]}, pooled Ridge fitted on train only. "
        "Prices in USD; predicted price = close_t * exp(r_hat); naive r_hat = 0. "
        "Skill = 1 - RMSE / naive RMSE (> 0 beats naive). Directional accuracy is "
        "compared with the always-up rate on the same days. RMSE pass rule: RMSE < $5.",
        "",
        "| Features | Ticker | Model | N | MAE $ | RMSE $ | RMSE % mean close | Skill | Dir acc | Always-up | RMSE < $5 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| {r['feature_set']} | {r['ticker']} | {r['model']} | {r['n']} | "
            f"{r['mae_dollars']:.3f} | {r['rmse_dollars']:.3f} | {r['rmse_pct_mean_close']:.2f}% | "
            f"{r['skill']:+.4f} | {r['directional_accuracy']:.3f} | {r['always_up_rate']:.3f} | "
            f"{'PASS' if r['rmse_under_5'] else 'FAIL'} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--tickers", default=None)
    ap.add_argument("--seq-len", dest="seq_len", type=int, default=None)
    args = ap.parse_args(argv)
    cfg = apply_overrides(load_config(args.config), {"tickers": args.tickers,
                                                     "seq_len": args.seq_len})
    # Tickers override: restrict features on disk to the chosen tickers.
    df = baseline_validation(cfg)
    out = resolve_path("reports/baseline_validation.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_table(df), encoding="utf-8")
    print(render_table(df))
    print(f"Wrote {out.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
