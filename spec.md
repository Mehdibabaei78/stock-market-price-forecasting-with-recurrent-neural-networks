# Agent Spec: Stock Price Forecasting with RNN and LSTM

Draft · 28 December 2026

You are a coding agent. Build the project described here, task by task, in the order of section 9. **MUST** marks a hard requirement.

## 1. Project overview

Given daily data for a stock up to day *t*, predict its closing price on the next trading day, *t+1*. Build two models, a simple (vanilla) RNN and an LSTM, train them under identical conditions, and compare them.

An LSTM adds gates and a cell state to a simple RNN, which helps it keep information over longer sequences. Whether that helps here is a question to test, not an assumption.

Daily prices are very noisy, and tomorrow’s close is usually near today’s. A model can therefore show a small price error while having no predictive skill. Every result MUST be compared with a naive baseline.

**In scope:** data pipeline, feature engineering, both models, tuning, evaluation, volatility analysis, command-line interface, report.

**Out of scope:** trading or order execution, investment advice, intraday data, news or sentiment data.

## 2. Working rules

- MUST finish a task’s “Done when” checks before the next task.
- MUST stop and ask the user at each **STOP** point.
- MUST NOT invent data or metric values. Report a missed target as missed.
- MUST NOT use test data for scaling, feature choice, tuning or early stopping.
- MUST set and record random seeds.
- Unit tests MUST run offline on small fixtures.
- Record assumptions and deviations in `docs/DECISIONS.md`.

## 3. Stack and layout

Python 3.11, PyTorch, pandas, NumPy, scikit-learn, `yfinance`, matplotlib, PyYAML, pytest. Pin versions. The code MUST run on CPU and use a GPU if present.

```text
configs/default.yaml
data/raw/  data/processed/
src/data/       # download, validate, split
src/features/   # indicators, sequences
src/models/     # baselines, rnn, lstm
src/train/      # training, tuning
src/eval/       # metrics, volatility, plots
src/cli.py
tests/
artifacts/      # checkpoints, scalers, run configs
reports/
docs/
```

Commands: `download`, `prepare`, `train`, `tune`, `evaluate`, `predict`. Each accepts `--config`; tickers, date range, model and sequence length can be overridden.

## 4. Data

- Source: Yahoo Finance through `yfinance`, an unofficial library. If downloads fail, accept a Kaggle CSV with the same columns (**STOP** to agree on the file).
- Fields: `date, ticker, open, high, low, close, volume`.
- Default tickers: `AAPL, MSFT, JPM, KO, XOM, TSLA`.
- Default range: 2015-01-01 to 2025-12-31. Note that the `end` argument of `yfinance` is exclusive.
- Use split- and dividend-adjusted prices (`auto_adjust=True`) and state this in the report.
- Cache raw files with download date and checksum. Re-runs read the cache, because Yahoo can revise history.
- Validate: sorted unique dates, positive prices, `low <= open, close <= high` within tolerance. Report gaps. Never back-fill.

**Chronological split by target date**, with no shuffling across splits:

| Split | Period |
| --- | --- |
| Train | 2015 to 2022 |
| Validation | 2023 |
| Test | 2024 to 2025 |

A validation or test window may use earlier rows as input. Sequences never cross tickers.

## 5. Features and sequences

All features at day *t* use data up to *t* only. Use scale-free values so one model can serve several stocks.

| Group | Features |
| --- | --- |
| Returns | 1-day log return of close |
| Candle | (high − low) / close; (close − open) / open |
| Volume | log volume change; volume / 20-day mean |
| Moving averages | close / SMA(5, 10, 20) − 1; EMA(12) / EMA(26) − 1 |
| Momentum | 10-day momentum; RSI(14); MACD histogram / close |
| Volatility | 20-day standard deviation of returns |

- Target: next-day log return r. Predicted price = close\_t × exp(r̂). Report errors in dollars.
- Fit the input and target scalers on train only, and save them.
- Sequence lengths to compare: 10, 20, 60. All lengths MUST be scored on the same target dates.
- Feature ablation on validation: (a) returns and volume, (b) all features.

## 6. Models and tuning

**Baselines:** naive (next close = today’s close) and a linear model (Ridge) on the same windows.

**RNN and LSTM:** one pooled model per type across all tickers, followed by a linear output. Both get the same search space and the same number of trials.

| Setting | Values |
| --- | --- |
| Hidden size | 32, 64, 128 |
| Layers | 1, 2 |
| Dropout (before output) | 0, 0.2, 0.4 |
| Learning rate | 1e-4 to 1e-2, log scale |
| Weight decay | 0, 1e-5, 1e-4 |
| Batch size | 32, 64, 128 |

- Loss: MSE or Huber. Optimizer: Adam. Clip gradient norm at 1.0.
- Overfitting controls: early stopping (patience 10), dropout, weight decay, learning-rate reduction on plateau.
- Random search, 20 trials per model and sequence length, selected by validation RMSE of the scaled return.
- Retrain the chosen setup with 5 seeds. Report mean and standard deviation.
- Log every trial to CSV and save learning curves.

## 7. Evaluation

Report per ticker and model, on test:

- MAE and RMSE in dollars.
- RMSE as a percentage of mean close, to compare stocks with different prices.
- Skill = 1 − model RMSE / naive RMSE. Above 0 means better than naive.
- Directional accuracy of the predicted return, beside the always-up rate for the same days.
- Plots: actual vs. predicted price, residuals, learning curves.

**Volatility sensitivity:**

1. Split test days into low, medium and high volatility, using the 20-day volatility known at *t*. Take the tercile limits from train.
2. Report all metrics per regime and model.
3. Stress test: scale or add noise to the input returns, recompute the dependent features, and measure how predictions change.

## 8. Acceptance criteria

| Criterion | Rule |
| --- | --- |
| Price error | Test RMSE < $5, reported pass or fail per ticker |
| Trend forecasting | Directional accuracy compared with the always-up rate on every ticker |
| Comparison | RNN, LSTM and both baselines in one table |
| Reproducibility | One documented command sequence rebuilds the results |
| Documentation | Feature and tuning choices recorded with evidence |

A $5 limit depends on the share price: it is loose for a low-priced stock and may be unreachable for a high-priced, volatile one. MUST NOT change tickers or dates to pass it. Passing it without positive skill does not show forecasting ability.

## 9. Tasks

| Task | Build | Done when |
| --- | --- | --- |
| T1 | Skeleton, config, download, validation | Data cached; quality report written |
| T2 | Features, split, scaling, sequences | Leakage, alignment and shape tests pass |
| T3 | Metrics and baselines | Metric tests pass; baseline validation table. **STOP**: confirm tickers and RMSE rule |
| T4 | RNN, LSTM, training loop | Both overfit a tiny batch; checkpoints reload |
| T5 | Tuning, sequence lengths, ablation | Trial log complete; final configs frozen |
| T6 | Final test run and volatility analysis | Tables and plots generated from saved models |
| T7 | CLI polish, README, report | A clean run following the README works |

The leakage test MUST show that changing data after day *t* leaves the features and input window for *t* unchanged.

## 10. Deliverables

- Code, tests, pinned requirements and README.
- Trained RNN and LSTM checkpoints with scalers and configs.
- `reports/report.md`: data, features, tuning, comparison, volatility analysis, limitations and improvements.

The report MUST discuss non-stationarity, market regime changes, selection bias in the ticker list, missing news data, and transaction costs. It can propose walk-forward validation, GRU or attention models, more features and prediction intervals. It MUST state that the output is not investment advice.
