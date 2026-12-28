"""Assemble reports/report.md from the generated tables and figures."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from src.train.final_train import load_final_configs
from src.utils.config import resolve_path


def _read(path: str) -> str:
    p = resolve_path(path)
    return p.read_text(encoding="utf-8") if p.exists() else f"_(missing: {path})_"


def _section(md: str) -> str:
    """Drop the top-level '# ...' line, keep the body."""
    lines = md.splitlines()
    if lines and lines[0].startswith("#"):
        lines = lines[1:]
    return "\n".join(lines).strip()


def build_report(cfg: dict) -> str:
    final = load_final_configs()
    cfgd = cfg["data"]
    comp = pd.read_csv(resolve_path("reports/test_comparison.csv"))
    stress = pd.read_csv(resolve_path("reports/stress_test.csv"))
    regimes = pd.read_csv(resolve_path("reports/volatility_regimes.csv"))

    nn = comp[comp["model"].isin(["rnn", "lstm"])]
    nn_pass = nn[nn["rmse_under_5"]]
    nn_skill_pos = nn[nn["skill_mean"] > 0]
    pass_list = ", ".join(f"{r['model'].upper()} {r['ticker']}" for _, r in nn_pass.iterrows()) or "none"
    fail_list = ", ".join(
        f"{r['model'].upper()} {r['ticker']}" for _, r in nn[nn["model"].isin(["rnn", "lstm"])].iterrows()
        if not r["rmse_under_5"]
    ) or "none"
    naive = comp[comp["model"] == "naive"].set_index("ticker")

    # Acceptance table per ticker (best NN model by mean test RMSE).
    acc_rows = []
    for ticker in sorted(set(comp["ticker"])):
        sub = comp[(comp["ticker"] == ticker)]
        best_nn = sub[sub["model"].isin(["rnn", "lstm"])].sort_values("rmse_dollars_mean").iloc[0]
        n_row = naive.loc[ticker]
        acc_rows.append(
            f"| {ticker} | {best_nn['model'].upper()} | ${best_nn['rmse_dollars_mean']:.3f} "
            f"(+-{best_nn['rmse_dollars_std']:.3f}) | "
            f"{'PASS' if best_nn['rmse_under_5'] else 'FAIL'} | "
            f"{best_nn['directional_accuracy_mean']:.3f} vs always-up {best_nn['always_up_rate_mean']:.3f} | "
            f"$\u00a0{best_nn['directional_accuracy_mean'] - best_nn['always_up_rate_mean']:+.3f} | "
            f"{best_nn['skill_mean']:+.4f} |"
        )

    best_skill = nn.loc[nn["rmse_dollars_mean"].idxmin()]
    rnn_mean = comp[comp["model"] == "rnn"].set_index("ticker")["rmse_dollars_mean"].mean()
    lstm_mean = comp[comp["model"] == "lstm"].set_index("ticker")["rmse_dollars_mean"].mean()
    naive_mean = naive["rmse_dollars_mean"].mean()

    reg = regimes[regimes["ticker"] == "ALL"]
    reg_lines = []
    for model in ("rnn", "lstm"):
        for regime in ("low", "medium", "high"):
            r = reg[(reg["model"] == model) & (reg["regime"] == regime)]
            if r.empty:
                continue
            r = r.iloc[0]
            reg_lines.append(
                f"| {model.upper()} | {regime} | {int(r['n'])} | {r['rmse_dollars']:.3f} | "
                f"{r['rmse_pct_mean_close']:.2f}% | {r['skill']:+.4f} | "
                f"{r['directional_accuracy']:.3f} | {r['rmse_dollars'] / r['naive_rmse_dollars'] if r['naive_rmse_dollars'] else float('nan'):.3f} |"
            )

    stress_lines = [
        f"| {r['model'].upper()} | {r['scenario']} | {r['mean_abs_change_return_bps']:.2f} | "
        f"{r['mean_abs_change_price_usd']:.3f} | {r['shocked_rmse_usd_mean']:.3f} | "
        f"{r['shocked_skill_mean']:+.4f} |"
        for _, r in stress.iterrows()
    ]

    rnn_spec = final["models"].get("rnn", {})
    lstm_spec = final["models"].get("lstm", {})

    md = f"""# Stock Price Forecasting with RNN and LSTM — Report

Generated {date.today().isoformat()} from saved models (`artifacts/models/`), frozen configs
(`artifacts/configs/final_configs.json`) and result tables in `reports/`.

> **This is a research/educational project. Nothing here is investment advice.**
> The output does not recommend buying or selling any security. Past price patterns do not
> predict future returns.

## 1. Summary

- Two pooled models (vanilla RNN and LSTM, one model per type across all 6 tickers) were
  trained under identical conditions and compared with a naive baseline (next close =
  today's close) and a Ridge baseline on the same windows.
- Mean test RMSE over tickers: naive ${naive_mean:.3f}, RNN ${rnn_mean:.3f}, LSTM ${lstm_mean:.3f}.
- Best neural model by mean test RMSE: {best_skill['model'].upper()} on {best_skill['ticker']}
  (RMSE ${best_skill['rmse_dollars_mean']:.3f}, skill {best_skill['skill_mean']:+.4f} vs naive).
- RMSE < $5 (mean over seeds): **PASS** for {pass_list}. **FAIL** for {fail_list}.
  A failed $5 test on a high-priced stock like TSLA does not by itself show a bad model;
  the naive RMSE on TSLA is already ~${naive.loc['TSLA', 'rmse_dollars_mean']:.2f}. Skill is the
  fair comparison.
- Neural models beat naive (skill > 0) on {len(nn_skill_pos)} of {len(nn)} ticker/model
  cases. Passing the $5 rule without positive skill does not show forecasting ability.

## 2. Data

- Source: Yahoo Finance through `yfinance` (unofficial). `auto_adjust=True`:
  **all OHLC prices are split- and dividend-adjusted**. Adjusted OHLC can differ from raw
  exchange prices, so dollar errors refer to adjusted prices.
- Tickers: {', '.join(cfgd['tickers'])}. Range {cfgd['start']} to {cfgd['end']}.
- Each ticker: 2766 rows (2015-01-02 .. 2025-12-31). Raw files are cached with download date
  and SHA-256 checksum (`data/raw/`); re-runs read the cache.
- Validation: sorted unique dates, positive prices, `low <= open, close <= high`, volume >= 0.
  Status PASS for all tickers; 103 missing Mon-Fri days per ticker, all single-day gaps
  (US exchange holidays). No back-fill. Full table: `reports/data_quality.md`.
- Split by **target date**: train 2015-2022, validation 2023, test 2024-2025. A validation
  or test window may use earlier rows as input. Sequences never cross tickers.

## 3. Features and target

Features at day t use data up to t only; all are scale-free so one model can serve several
stocks with different price levels.

| Group | Features |
| --- | --- |
| Returns | `ret_1` = 1-day log return of close |
| Candle | `hl_range` = (high-low)/close; `body` = (close-open)/open |
| Volume | `vol_log_change` = log1p(volume_t) - log1p(volume_{{t-1}}); `vol_ratio` = volume / 20-day mean volume |
| Moving averages | `close_sma5`, `close_sma10`, `close_sma20` = close/SMA - 1; `ema_ratio` = EMA(12)/EMA(26) - 1 |
| Momentum | `mom_10` = 10-day momentum; `rsi_14` = RSI(14, Wilder); `macd_hist_close` = MACD histogram / close |
| Volatility | `vol20` = 20-day standard deviation of 1-day log returns |

- Target: next-day log return r = log(close_{{t+1}} / close_t). Predicted price =
  close_t * exp(r_hat). Errors are reported in dollars.
- Feature and target scalers (`StandardScaler`) are fitted on **train only** and saved under
  `artifacts/scalers/`. Test data was never used for scaling, feature choice, tuning or
  early stopping.
- Warm-up: 33 rows per ticker have NaN (EMA/MACD/volatility windows) and are dropped.
- Sequence lengths compared: 10, 20, 60. Validation and test windows are restricted to the
  target dates common to all three lengths.
- Leakage test (`tests/test_features.py::test_no_lookahead_changing_future_leaves_past_unchanged`):
  changing prices/volume after day t leaves every feature and the input window ending at t
  unchanged. Alignment tests check window, target, reference close and decoding.

## 4. Models and training

- **Baselines:** naive (r_hat = 0, price = close_t) and `Ridge(alpha=1.0)` on flattened
  windows of scaled features (pooled, fitted on train only).
- **RNN and LSTM:** input (batch, L, 13) → `nn.RNN` / `nn.LSTM` (hidden 32/64/128, 1-2 layers,
  dropout 0/0.2/0.4 before the linear output) → linear head of size 1 (scaled return).
- Loss MSE or Huber, optimizer Adam, gradient norm clipped at 1.0, early stopping
  (patience 10) on validation RMSE of the scaled return, ReduceLROnPlateau (factor 0.5,
  patience 5), weight decay 0, 1e-5, 1e-4, batch size 32, 64, 128.
- All random seeds are set and recorded (`seed` in config, checkpoint metadata and trial log).
- Device: code uses CUDA when `torch.cuda.is_available()`, otherwise CPU. This run used CPU
  (the CUDA wheel could not be downloaded; see `docs/DECISIONS.md` D1).

## 5. Tuning

{_section(_read('reports/tuning_summary.md'))}

## 6. Test comparison

{_section(_read('reports/test_comparison.md'))}

## 7. Volatility sensitivity

### 7.1 Volatility regimes

{_section(_read('reports/volatility_regimes.md'))}

### 7.2 Stress test

{_section(_read('reports/stress_test.md'))}

## 8. Acceptance criteria

| Criterion | Rule | Result |
| --- | --- | --- |
| Price error | Test RMSE < $5, reported pass/fail per ticker | See table below; neural pass: {pass_list}; fail: {fail_list} |
| Trend forecasting | Directional accuracy compared with always-up rate on every ticker | See table below and test comparison table |
| Comparison | RNN, LSTM and both baselines in one table | Table in section 6 (`reports/test_comparison.md`) |
| Reproducibility | One documented command sequence rebuilds the results | Section 11 and README |
| Documentation | Feature and tuning choices recorded with evidence | Sections 3-5, `docs/DECISIONS.md` |

Best neural model per ticker on test (mean of 5 seeds):

| Ticker | Model | Test RMSE $ | RMSE < $5 | Dir acc vs always-up | Dir acc - always-up | Skill vs naive |
| --- | --- | ---: | --- | --- | ---: | ---: |
{chr(10).join(acc_rows)}

## 9. Limitations

- **Non-stationarity:** return distributions, volatility and price levels change over time.
  A model fitted to 2015-2022 patterns may not hold in 2024-2025; the test window is one
  specific period.
- **Market regime changes:** 2015-2022 includes calm years, COVID-2020 and the 2022 selloff;
  test includes 2024-2025. Validation chooses one setup for the whole period, so performance
  differs a lot by volatility regime (section 7).
- **Selection bias in the ticker list:** AAPL, MSFT, JPM, KO, XOM, TSLA are large, well-known
  survivors. This list over-represents successful firms (survivorship bias) and is not a
  random sample of stocks.
- **No news or sentiment data:** prices alone miss earnings, macro news, and firm events
  that move prices. Only past OHLCV is used.
- **Transaction costs:** no trading strategy is evaluated. Even a model with positive skill
  would need to overcome spreads, commissions, slippage and taxes; the naive comparison
  ignores them too.
- **$5 rule:** the dollar threshold depends on share price and volatility; it is loose for
  low-priced stocks and hard for high-priced volatile ones. It is reported, not tuned.
- **Data source:** Yahoo Finance via `yfinance` is unofficial and can revise history; caches
  are checksummed so the exact inputs are recorded, but point-in-time data (what was known
  on day t) is not guaranteed for corporate actions.
- **Single split:** one fixed validation/test split was used (per SPEC), not walk-forward.
- **Hardware:** training ran on CPU; results may differ slightly on GPU hardware due to
  non-deterministic kernels.

## 10. Proposed improvements

- **Walk-forward validation:** roll train/validation forward (expanding or sliding window)
  and re-tune periodically, instead of one fixed split.
- **GRU or attention models:** GRU as a lighter alternative; temporal attention or a
  Transformer encoder to weight distant days.
- **More features:** realised skew/kurtosis, ATR, cross-asset features (market index,
  sector ETF, rates, oil, VIX), calendar effects.
- **Prediction intervals:** quantile regression or heteroscedastic loss to report ranges
  instead of a single number.
- **Filtered volatility model / regime-switching:** separate models for low/high volatility
  regimes.
- **Trading simulation with costs:** a backtest with spread, commission and slippage to
  check whether any skill survives costs.

## 11. Reproducibility

From the project root, in this order (see README for details):

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows; use source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
python -m src.cli download        # caches raw data, writes reports/data_quality.md
python -m src.cli prepare         # features + train-only scalers
python -m src.cli tune            # random search, ablation, frozen final configs
python -m src.cli train           # 5 seeds per model, checkpoints in artifacts/models/
python -m src.cli evaluate        # test tables, volatility analysis, plots, reports
python -m src.cli predict         # next-day prediction from the saved models
python -m pytest -q               # offline unit tests
```

The raw data files' checksums are in `data/raw/*.meta.json`. Tuning in this run used
`--jobs 5 --threads-per-job 4` (CPU parallel trials); results do not depend on the
parallelism because each trial is randomly seeded by trial index.

## 12. Deliverables

- Code (`src/`), tests (`tests/`), pinned requirements (`requirements.txt`), README.
- Checkpoints with histories under `artifacts/models/`, scalers under `artifacts/scalers/`,
  frozen configs under `artifacts/configs/final_configs.json`, tuning logs under
  `artifacts/tuning/`.
- Report `reports/report.md`, comparison tables (`reports/test_comparison.md`,
  `reports/test_comparison.csv`), volatility tables (`reports/volatility_regimes.*`,
  `reports/stress_test.*`), data quality (`reports/data_quality.md`), figures
  (`reports/figures/`).
- Decisions and assumptions: `docs/DECISIONS.md`.
"""
    return md


def write_report(cfg: dict) -> Path:
    path = resolve_path("reports/report.md")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_report(cfg), encoding="utf-8")
    return path
