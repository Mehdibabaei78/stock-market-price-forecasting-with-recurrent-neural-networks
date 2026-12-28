# Stock Price Forecasting with RNN and LSTM — Report

Generated 2026-12-28 from saved models (`artifacts/models/`), frozen configs
(`artifacts/configs/final_configs.json`) and result tables in `reports/`.

> **This is a research/educational project. Nothing here is investment advice.**
> The output does not recommend buying or selling any security. Past price patterns do not
> predict future returns.

## 1. Summary

- Two pooled models (vanilla RNN and LSTM, one model per type across all 6 tickers) were
  trained under identical conditions and compared with a naive baseline (next close =
  today's close) and a Ridge baseline on the same windows.
- Mean test RMSE over tickers: naive $4.440, RNN $4.450, LSTM $4.435.
- Best neural model by mean test RMSE: LSTM on KO
  (RMSE $0.618, skill -0.0003 vs naive).
- RMSE < $5 (mean over seeds): **PASS** for LSTM AAPL, LSTM JPM, LSTM KO, LSTM XOM, RNN AAPL, RNN JPM, RNN KO, RNN XOM. **FAIL** for LSTM MSFT, LSTM TSLA, RNN MSFT, RNN TSLA.
  A failed $5 test on a high-priced stock like TSLA does not by itself show a bad model;
  the naive RMSE on TSLA is already ~$11.53. Skill is the
  fair comparison.
- Neural models beat naive (skill > 0) on 4 of 12 ticker/model
  cases. Passing the $5 rule without positive skill does not show forecasting ability.

## 2. Data

- Source: Yahoo Finance through `yfinance` (unofficial). `auto_adjust=True`:
  **all OHLC prices are split- and dividend-adjusted**. Adjusted OHLC can differ from raw
  exchange prices, so dollar errors refer to adjusted prices.
- Tickers: AAPL, MSFT, JPM, KO, XOM, TSLA. Range 2015-01-01 to 2025-12-31.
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
| Volume | `vol_log_change` = log1p(volume_t) - log1p(volume_{t-1}); `vol_ratio` = volume / 20-day mean volume |
| Moving averages | `close_sma5`, `close_sma10`, `close_sma20` = close/SMA - 1; `ema_ratio` = EMA(12)/EMA(26) - 1 |
| Momentum | `mom_10` = 10-day momentum; `rsi_14` = RSI(14, Wilder); `macd_hist_close` = MACD histogram / close |
| Volatility | `vol20` = 20-day standard deviation of 1-day log returns |

- Target: next-day log return r = log(close_{t+1} / close_t). Predicted price =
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

Random search: 20 trials per model type and sequence length, identical search space for RNN and LSTM, paired hyperparameter samples across model types (same sample for a given length and trial index). Selection: validation RMSE of scaled return (common validation target dates). Trials: `artifacts/tuning/trials.csv`; learning curves: `artifacts/tuning/histories/`.

## Sequence-length comparison on validation (best trial per model and length)

| Model | L | Trial | Hidden | Layers | Dropout | LR | Weight decay | Batch | Loss | Val RMSE (scaled) | Val RMSE $ | Val skill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| lstm | 10 | 0 | 64 | 2 | 0.4 | 6.32e-03 | 1e-05 | 64 | mse | 0.8579 | 3.690 | +0.0030 |
| lstm | 20 | 17 | 128 | 2 | 0.4 | 3.68e-03 | 1e-05 | 64 | mse | 0.8551 | 3.679 | +0.0057 |
| lstm | 60 | 3 | 64 | 2 | 0.4 | 7.29e-03 | 1e-05 | 64 | mse | 0.8526 | 3.675 | +0.0068 |
| rnn | 10 | 13 | 128 | 2 | 0.4 | 1.79e-04 | 1e-05 | 32 | mse | 0.8610 | 3.681 | +0.0053 |
| rnn | 20 | 2 | 128 | 1 | 0.4 | 1.77e-03 | 0.0001 | 32 | mse | 0.8615 | 3.677 | +0.0063 |
| rnn | 60 | 10 | 128 | 2 | 0.0 | 4.84e-04 | 0.0001 | 32 | huber | 0.8593 | 3.687 | +0.0038 |

## Feature ablation on validation (chosen setup per model, seeds 0,1,2)

| Model | L | Features | Count | Val RMSE (scaled) mean +- std | Val RMSE $ mean | Val skill | Dir acc |
| --- | ---: | --- | ---: | --- | ---: | ---: | ---: |
| lstm | 60 | all | 13 | 0.8595 +- 0.0053 | 3.684 | +0.0046 | 0.538 |
| lstm | 60 | returns_volume | 3 | 0.8656 +- 0.0007 | 3.694 | +0.0017 | 0.536 |
| rnn | 60 | all | 13 | 0.8652 +- 0.0001 | 3.697 | +0.0009 | 0.530 |
| rnn | 60 | returns_volume | 3 | 0.8674 +- 0.0003 | 3.694 | +0.0017 | 0.536 |

## Frozen final setups

- **LSTM**: seq_len 60, hidden 64, layers 2, dropout 0.4, lr 7.295e-03, weight decay 1e-05, batch 64, loss mse, val RMSE (scaled) 0.8526.
- **RNN**: seq_len 60, hidden 128, layers 2, dropout 0.0, lr 4.839e-04, weight decay 0.0001, batch 32, loss huber, val RMSE (scaled) 0.8593.

## 6. Test comparison

Target dates in the test split (2024-2025), common to all sequence lengths (L = 10, 20, 60). Predicted price = close_t * exp(r_hat). Dollar errors are in USD. Skill = 1 - RMSE / naive RMSE (> 0 beats naive). Directional accuracy is shown beside the always-up rate on the same days. Neural models: mean over 5 seeds (+- std of RMSE); baselines are deterministic (seed -1). Acceptance rule: RMSE < $5 (PASS/FAIL on the mean RMSE).

| Model | Ticker | N | MAE $ | RMSE $ | RMSE % mean close | Skill | Dir acc | Always-up | RMSE < $5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| naive | AAPL | 502 | 2.477 | 3.655 | 1.68% | +0.0000 | 0.002 | 0.544 | PASS |
| ridge | AAPL | 502 | 2.815 | 3.909 | 1.79% | -0.0697 | 0.514 | 0.544 | PASS |
| rnn | AAPL | 502 | 2.488 +- 0.003 | 3.665 +- 0.013 | 1.68% | -0.0029 +- 0.0036 | 0.503 +- 0.014 | 0.544 | PASS (5/5 seeds) |
| lstm | AAPL | 502 | 2.462 +- 0.008 | 3.621 +- 0.023 | 1.66% | +0.0091 +- 0.0063 | 0.546 +- 0.004 | 0.544 | PASS (5/5 seeds) |
| naive | JPM | 502 | 2.407 | 3.552 | 1.52% | +0.0000 | 0.002 | 0.572 | PASS |
| ridge | JPM | 502 | 2.600 | 3.754 | 1.60% | -0.0569 | 0.528 | 0.572 | PASS |
| rnn | JPM | 502 | 2.410 +- 0.015 | 3.555 +- 0.006 | 1.52% | -0.0009 +- 0.0016 | 0.529 +- 0.021 | 0.572 | PASS (5/5 seeds) |
| lstm | JPM | 502 | 2.387 +- 0.004 | 3.536 +- 0.009 | 1.51% | +0.0046 +- 0.0025 | 0.572 +- 0.005 | 0.572 | PASS (5/5 seeds) |
| naive | KO | 502 | 0.457 | 0.618 | 0.98% | +0.0000 | 0.012 | 0.510 | PASS |
| ridge | KO | 502 | 0.500 | 0.673 | 1.07% | -0.0891 | 0.522 | 0.510 | PASS |
| rnn | KO | 502 | 0.460 +- 0.003 | 0.621 +- 0.003 | 0.99% | -0.0051 +- 0.0043 | 0.494 +- 0.021 | 0.510 | PASS (5/5 seeds) |
| lstm | KO | 502 | 0.458 +- 0.001 | 0.618 +- 0.001 | 0.98% | -0.0003 +- 0.0009 | 0.510 +- 0.001 | 0.510 | PASS (5/5 seeds) |
| naive | MSFT | 502 | 4.181 | 5.866 | 1.35% | +0.0000 | 0.000 | 0.538 | FAIL |
| ridge | MSFT | 502 | 4.703 | 6.367 | 1.46% | -0.0854 | 0.498 | 0.538 | FAIL |
| rnn | MSFT | 502 | 4.208 +- 0.021 | 5.882 +- 0.017 | 1.35% | -0.0027 +- 0.0029 | 0.506 +- 0.020 | 0.538 | FAIL (0/5 seeds) |
| lstm | MSFT | 502 | 4.169 +- 0.004 | 5.861 +- 0.003 | 1.35% | +0.0009 +- 0.0005 | 0.541 +- 0.002 | 0.538 | FAIL (0/5 seeds) |
| naive | TSLA | 502 | 8.366 | 11.529 | 3.93% | +0.0000 | 0.000 | 0.504 | FAIL |
| ridge | TSLA | 502 | 9.369 | 12.760 | 4.35% | -0.1068 | 0.502 | 0.504 | FAIL |
| rnn | TSLA | 502 | 8.384 +- 0.021 | 11.546 +- 0.026 | 3.93% | -0.0015 +- 0.0023 | 0.497 +- 0.016 | 0.504 | FAIL (0/5 seeds) |
| lstm | TSLA | 502 | 8.405 +- 0.050 | 11.557 +- 0.047 | 3.94% | -0.0024 +- 0.0041 | 0.502 +- 0.007 | 0.504 | FAIL (0/5 seeds) |
| naive | XOM | 502 | 1.076 | 1.419 | 1.34% | +0.0000 | 0.006 | 0.526 | PASS |
| ridge | XOM | 502 | 1.186 | 1.550 | 1.47% | -0.0921 | 0.472 | 0.526 | PASS |
| rnn | XOM | 502 | 1.084 +- 0.004 | 1.429 +- 0.003 | 1.35% | -0.0068 +- 0.0025 | 0.490 +- 0.017 | 0.526 | PASS (5/5 seeds) |
| lstm | XOM | 502 | 1.075 +- 0.001 | 1.416 +- 0.002 | 1.34% | +0.0020 +- 0.0017 | 0.526 +- 0.001 | 0.526 | PASS (5/5 seeds) |

## 7. Volatility sensitivity

### 7.1 Volatility regimes

Tercile limits from train `vol20`: q1 = 0.01127, q2 = 0.01878 (daily log-return std). Low: vol20 <= q1; high: vol20 > q2; medium: between. Metrics averaged over seeds; values are pooled across tickers (`ticker = ALL`); per-ticker rows are in `reports/volatility_regimes.csv`.

| Model | Regime | N | MAE $ | RMSE $ | RMSE % mean close | Skill | Dir acc | Always-up | Naive RMSE $ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| naive | low | 1057 | 1.656 | 2.959 | 1.60% | +0.0000 | 0.008 | 0.535 | 2.959 |
| rnn | low | 1057 | 1.660 | 2.961 | 1.60% | -0.0006 | 0.499 | 0.535 | 2.959 |
| lstm | low | 1057 | 1.645 | 2.952 | 1.60% | +0.0022 | 0.536 | 0.535 | 2.959 |
| naive | medium | 1238 | 2.325 | 3.701 | 1.62% | +0.0000 | 0.002 | 0.528 | 3.701 |
| rnn | medium | 1238 | 2.349 | 3.730 | 1.63% | -0.0081 | 0.502 | 0.528 | 3.701 |
| lstm | medium | 1238 | 2.326 | 3.707 | 1.62% | -0.0018 | 0.529 | 0.528 | 3.701 |
| naive | high | 717 | 6.822 | 10.023 | 3.60% | +0.0000 | 0.001 | 0.534 | 10.023 |
| rnn | high | 717 | 6.824 | 10.028 | 3.61% | -0.0005 | 0.511 | 0.534 | 10.023 |
| lstm | high | 717 | 6.830 | 10.029 | 3.61% | -0.0006 | 0.534 | 0.534 | 10.023 |
| naive | all | 3012 | 3.161 | 5.711 | 2.54% | +0.0000 | 0.004 | 0.532 | 5.711 |
| rnn | all | 3012 | 3.172 | 5.721 | 2.54% | -0.0018 | 0.503 | 0.532 | 5.711 |
| lstm | all | 3012 | 3.159 | 5.714 | 2.54% | -0.0006 | 0.533 | 0.532 | 5.711 |

### 7.2 Stress test

From the first test date on, the daily return path is perturbed (`scale`: each day's log return multiplied by a factor; `noise`: Gaussian noise added to each day's log return), OHLC prices are recomputed as `price_t * exp(cumulative shock)` and all close-dependent features and targets are recomputed. Windows are rebuilt and predictions compared with the unshocked predictions (mean over 5 seeds). Change in predicted return is in basis points.

| Model | Scenario | Mean |d r_hat| (bps) | Mean |d price| $ | Shocked RMSE $ | Shocked skill |
| --- | --- | ---: | ---: | ---: | ---: |
| lstm | scale_x1.5 | 6.31 | 30.035 | 9.733 | +0.0009 |
| lstm | scale_x2.0 | 13.65 | 66.040 | 15.237 | -0.0010 |
| lstm | scale_x0.5 | 3.96 | 25.397 | 2.603 | -0.0044 |
| lstm | noise_sigma_0.01 | 2.13 | 32.247 | 6.106 | -0.0008 |
| lstm | noise_sigma_0.02 | 5.09 | 62.999 | 7.573 | -0.0017 |
| rnn | scale_x1.5 | 5.43 | 30.007 | 9.753 | -0.0012 |
| rnn | scale_x2.0 | 10.16 | 65.932 | 15.237 | -0.0010 |
| rnn | scale_x0.5 | 5.93 | 25.390 | 2.612 | -0.0081 |
| rnn | noise_sigma_0.01 | 5.90 | 32.249 | 6.122 | -0.0035 |
| rnn | noise_sigma_0.02 | 11.96 | 62.994 | 7.600 | -0.0049 |

## 8. Acceptance criteria

| Criterion | Rule | Result |
| --- | --- | --- |
| Price error | Test RMSE < $5, reported pass/fail per ticker | See table below; neural pass: LSTM AAPL, LSTM JPM, LSTM KO, LSTM XOM, RNN AAPL, RNN JPM, RNN KO, RNN XOM; fail: LSTM MSFT, LSTM TSLA, RNN MSFT, RNN TSLA |
| Trend forecasting | Directional accuracy compared with always-up rate on every ticker | See table below and test comparison table |
| Comparison | RNN, LSTM and both baselines in one table | Table in section 6 (`reports/test_comparison.md`) |
| Reproducibility | One documented command sequence rebuilds the results | Section 11 and README |
| Documentation | Feature and tuning choices recorded with evidence | Sections 3-5, `docs/DECISIONS.md` |

Best neural model per ticker on test (mean of 5 seeds):

| Ticker | Model | Test RMSE $ | RMSE < $5 | Dir acc vs always-up | Dir acc - always-up | Skill vs naive |
| --- | --- | ---: | --- | --- | ---: | ---: |
| AAPL | LSTM | $3.621 (+-0.023) | PASS | 0.546 vs always-up 0.544 | $ +0.002 | +0.0091 |
| JPM | LSTM | $3.536 (+-0.009) | PASS | 0.572 vs always-up 0.572 | $ +0.000 | +0.0046 |
| KO | LSTM | $0.618 (+-0.001) | PASS | 0.510 vs always-up 0.510 | $ +0.000 | -0.0003 |
| MSFT | LSTM | $5.861 (+-0.003) | FAIL | 0.541 vs always-up 0.538 | $ +0.003 | +0.0009 |
| TSLA | RNN | $11.546 (+-0.026) | FAIL | 0.497 vs always-up 0.504 | $ -0.007 | -0.0015 |
| XOM | LSTM | $1.416 (+-0.002) | PASS | 0.526 vs always-up 0.526 | $ +0.000 | +0.0020 |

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
