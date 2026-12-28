## Volatility regimes (test)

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
