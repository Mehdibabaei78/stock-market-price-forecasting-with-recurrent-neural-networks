"""Command-line interface.

Usage: python -m src.cli <command> --config configs/default.yaml [overrides]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.utils.config import PROJECT_ROOT, apply_overrides, load_config, resolve_path
from src.utils.seed import set_seed


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default="configs/default.yaml", help="Path to YAML config")
    p.add_argument("--tickers", default=None, help="Comma-separated ticker override")
    p.add_argument("--start", default=None, help="Override data start date (YYYY-MM-DD)")
    p.add_argument("--end", default=None, help="Override data end date (YYYY-MM-DD)")
    p.add_argument("--model", default=None, choices=["rnn", "lstm", "ridge", "naive"],
                   help="Model override")
    p.add_argument("--seq-len", dest="seq_len", type=int, default=None,
                   help="Sequence length override")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="stock-forecast", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download", help="Download raw data and write the quality report")
    _add_common(p_dl)
    p_dl.add_argument("--refresh", action="store_true", help="Ignore the cache and download again")

    p_prep = sub.add_parser("prepare", help="Build features, fit train-only scalers")
    _add_common(p_prep)
    p_train = sub.add_parser("train", help="Retrain frozen setups with 5 seeds")
    _add_common(p_train)
    p_train.add_argument("--jobs", type=int, default=1, help="Parallel worker processes")
    p_train.add_argument("--threads-per-job", dest="threads_per_job", type=int, default=4)
    p_tune = sub.add_parser("tune", help="Random search tuning, length comparison, ablation")
    _add_common(p_tune)
    p_tune.add_argument("--n-trials", dest="n_trials", type=int, default=None)
    p_tune.add_argument("--seq-lens", dest="seq_lens", default=None,
                        help="Comma-separated sequence lengths for this run")
    p_tune.add_argument("--max-epochs", dest="max_epochs", type=int, default=None)
    p_tune.add_argument("--jobs", type=int, default=1, help="Parallel worker processes")
    p_tune.add_argument("--threads-per-job", dest="threads_per_job", type=int, default=4)
    _add_common(sub.add_parser("evaluate", help="Evaluate saved models"))
    _add_common(sub.add_parser("predict", help="Predict next-day close"))
    return parser


def _cfg(args: argparse.Namespace) -> dict:
    cfg = load_config(args.config)
    return apply_overrides(
        cfg,
        {
            "tickers": args.tickers,
            "start": args.start,
            "end": args.end,
            "model": args.model,
            "seq_len": args.seq_len,
        },
    )


def cmd_download(args: argparse.Namespace) -> int:
    from src.data.download import download_ticker, load_raw_file
    from src.data.validate import check_all, passes, render_quality_report

    cfg = _cfg(args)
    set_seed(int(cfg.get("seed", 42)))
    dcfg = cfg["data"]
    raw_dir = resolve_path(dcfg["raw_dir"])
    start, end = str(dcfg["start"]), str(dcfg["end"])
    tickers = [t.upper() for t in dcfg["tickers"]]

    frames = {}
    metas = {}
    for ticker in tickers:
        res = download_ticker(
            ticker,
            start,
            end,
            raw_dir,
            use_cache=bool(dcfg.get("use_cache", True)),
            adjust=bool(dcfg.get("adjust", True)),
            force=bool(args.refresh),
        )
        frames[ticker] = load_raw_file(res.path)
        metas[ticker] = json.loads(res.meta_path.read_text(encoding="utf-8"))
        print(f"[{res.status}] {ticker}: {res.rows} rows -> {res.path.relative_to(PROJECT_ROOT)}")

    tol = float(cfg.get("validation", {}).get("price_tolerance", 1e-6))
    results = check_all(frames, tolerance=tol)

    meta_lines = ["Source: Yahoo Finance via `yfinance`, `auto_adjust=True` "
                  "(split- and dividend-adjusted OHLC prices).", ""]
    meta_lines.append("| Ticker | Downloaded (UTC) | Requested range | Rows | SHA-256 |")
    meta_lines.append("| --- | --- | --- | ---: | --- |")
    for t in tickers:
        m = metas[t]
        meta_lines.append(
            f"| {t} | {m['downloaded_at_utc']} | {m['requested_start']} .. "
            f"{m['requested_end_inclusive']} | {m['rows']} | `{m['sha256'][:16]}…` |"
        )
    report = render_quality_report(results, "\n".join(meta_lines))
    out = resolve_path("reports/data_quality.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    print(f"Quality report -> {out.relative_to(PROJECT_ROOT)}")

    failures = [q.ticker for q in results if not passes(q)]
    if failures:
        print(f"Validation FAILED for: {', '.join(failures)}", file=sys.stderr)
        return 1
    print("Validation passed for all tickers.")
    return 0


def cmd_prepare(args: argparse.Namespace) -> int:
    from src.features.prepare import prepare

    cfg = _cfg(args)
    set_seed(int(cfg.get("seed", 42)))
    manifest = prepare(cfg)
    for t, info in manifest["summary"]["tickers"].items():
        print(f"{t}: {info['rows']} rows, warm-up {info['warmup_rows_dropped']}, "
              f"first valid {info['first_valid_date']}")
    for fset, info in manifest["summary"]["scalers"].items():
        print(f"scaler[{fset}]: {info['features']} features, target mean={info['target_mean']:.6g}, "
              f"scale={info['target_scale']:.6g}")
    print("Features -> data/processed/, scalers -> artifacts/scalers/")
    return 0


def cmd_tune(args: argparse.Namespace) -> int:
    from src.train.tune import run_tune

    cfg = _cfg(args)
    set_seed(int(cfg.get("seed", 42)))
    seq_lens = ([int(x) for x in args.seq_lens.split(",")] if args.seq_lens else None)
    models = [args.model] if args.model in ("rnn", "lstm") else None
    final = run_tune(cfg, models=models, n_trials=args.n_trials, seq_lens=seq_lens,
                     max_epochs=args.max_epochs, jobs=args.jobs,
                     threads_per_job=args.threads_per_job)
    if final:
        print("Final configs frozen in artifacts/configs/final_configs.json")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from src.train.final_train import train_final

    cfg = _cfg(args)
    set_seed(int(cfg.get("seed", 42)))
    models = [args.model] if args.model in ("rnn", "lstm") else None
    df = train_final(cfg, models=models, jobs=getattr(args, "jobs", 1),
                     threads_per_job=getattr(args, "threads_per_job", 4))
    print(df[['model', 'seq_len', 'seed', 'val_rmse_scaled', 'val_rmse_dollars',
              'best_epoch', 'epochs_run']].to_string(index=False))
    print("Checkpoints -> artifacts/models/")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from src.eval.evaluate import (
        aggregate_metrics, compute_test_metrics, load_eval_datasets, model_predictions_test,
        render_comparison_md, render_tuning_summary_md,
    )
    from src.eval.plots import plot_learning_curves, plot_price_and_residuals
    from src.eval.report import write_report
    from src.eval.volatility import regime_metrics, render_regime_md, render_stress_md, stress_test

    cfg = _cfg(args)
    set_seed(int(cfg.get("seed", 42)))
    by_len, info, feats = load_eval_datasets(cfg)
    final = info["final"]
    f_sc, t_sc, cols = info["scaler"]
    rmse_threshold = float(cfg.get("evaluation", {}).get("rmse_threshold_dollars", 5.0))

    metrics = compute_test_metrics(cfg, by_len, info)
    reports = resolve_path("reports")
    reports.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(reports / "test_metrics.csv", index=False)
    agg = aggregate_metrics(metrics)
    agg.to_csv(reports / "test_comparison.csv", index=False)
    (reports / "test_comparison.md").write_text(render_comparison_md(agg), encoding="utf-8")

    preds = model_predictions_test(by_len, final)
    regime_df, terciles = regime_metrics(preds, feats, cols, cfg["splits"]["train"][1],
                                         rmse_threshold)
    regime_df.to_csv(reports / "volatility_regimes.csv", index=False)
    (reports / "volatility_regimes.md").write_text(render_regime_md(regime_df, terciles),
                                                   encoding="utf-8")

    stress = stress_test(feats, final, {"feature_scaler": f_sc, "target_scaler": t_sc, "cols": cols},
                         preds, cfg)
    stress.to_csv(reports / "stress_test.csv", index=False)
    (reports / "stress_test.md").write_text(render_stress_md(stress), encoding="utf-8")

    figs = plot_price_and_residuals(preds) + plot_learning_curves()
    (reports / "tuning_summary.md").write_text(render_tuning_summary_md(cfg), encoding="utf-8")
    report_path = write_report(cfg)

    print(render_comparison_md(agg))
    print(render_stress_md(stress))
    print(f"Figures: {len(figs)} files in reports/figures/")
    print(f"Report: {report_path.relative_to(PROJECT_ROOT)}")
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    from src.models.predict import predict_next_day

    cfg = _cfg(args)
    set_seed(int(cfg.get("seed", 42)))
    models = [args.model] if args.model in ("rnn", "lstm") else None
    pred = predict_next_day(cfg, models=models)
    out = resolve_path("reports/predictions.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    pred.to_csv(out, index=False)
    print(pred.to_string(index=False))
    print(f"Predictions -> {out.relative_to(PROJECT_ROOT)} (not investment advice)")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    commands = {
        "download": cmd_download, "prepare": cmd_prepare, "tune": cmd_tune,
        "train": cmd_train, "evaluate": cmd_evaluate, "predict": cmd_predict,
    }
    if args.command in commands:
        return commands[args.command](args)
    print(f"Command '{args.command}' is not implemented yet (coming in a later task).",
          file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
