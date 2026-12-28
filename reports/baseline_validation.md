# Baseline validation table (T3)

Split: `val` (target dates in the validation period), sequence length 20, pooled Ridge fitted on train only. Prices in USD; predicted price = close_t * exp(r_hat); naive r_hat = 0. Skill = 1 - RMSE / naive RMSE (> 0 beats naive). Directional accuracy is compared with the always-up rate on the same days. RMSE pass rule: RMSE < $5.

| Features | Ticker | Model | N | MAE $ | RMSE $ | RMSE % mean close | Skill | Dir acc | Always-up | RMSE < $5 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| returns_volume | AAPL | naive | 250 | 1.637 | 2.121 | 1.25% | +0.0000 | 0.004 | 0.560 | PASS |
| returns_volume | AAPL | ridge | 250 | 1.629 | 2.111 | 1.24% | +0.0045 | 0.504 | 0.560 | PASS |
| returns_volume | JPM | naive | 250 | 1.223 | 1.682 | 1.26% | +0.0000 | 0.000 | 0.568 | PASS |
| returns_volume | JPM | ridge | 250 | 1.241 | 1.691 | 1.26% | -0.0056 | 0.496 | 0.568 | PASS |
| returns_volume | KO | naive | 250 | 0.336 | 0.450 | 0.83% | +0.0000 | 0.012 | 0.508 | PASS |
| returns_volume | KO | ridge | 250 | 0.356 | 0.474 | 0.88% | -0.0532 | 0.452 | 0.508 | PASS |
| returns_volume | MSFT | naive | 250 | 3.599 | 4.651 | 1.52% | +0.0000 | 0.000 | 0.552 | PASS |
| returns_volume | MSFT | ridge | 250 | 3.620 | 4.630 | 1.51% | +0.0046 | 0.484 | 0.552 | PASS |
| returns_volume | TSLA | naive | 250 | 5.395 | 7.117 | 3.27% | +0.0000 | 0.000 | 0.548 | FAIL |
| returns_volume | TSLA | ridge | 250 | 5.442 | 7.196 | 3.31% | -0.0111 | 0.496 | 0.548 | FAIL |
| returns_volume | XOM | naive | 250 | 1.175 | 1.535 | 1.58% | +0.0000 | 0.000 | 0.504 | PASS |
| returns_volume | XOM | ridge | 250 | 1.220 | 1.584 | 1.63% | -0.0317 | 0.456 | 0.504 | PASS |
| all | AAPL | naive | 250 | 1.637 | 2.121 | 1.25% | +0.0000 | 0.004 | 0.560 | PASS |
| all | AAPL | ridge | 250 | 1.659 | 2.151 | 1.27% | -0.0144 | 0.536 | 0.560 | PASS |
| all | JPM | naive | 250 | 1.223 | 1.682 | 1.26% | +0.0000 | 0.000 | 0.568 | PASS |
| all | JPM | ridge | 250 | 1.244 | 1.699 | 1.27% | -0.0106 | 0.508 | 0.568 | PASS |
| all | KO | naive | 250 | 0.336 | 0.450 | 0.83% | +0.0000 | 0.012 | 0.508 | PASS |
| all | KO | ridge | 250 | 0.350 | 0.474 | 0.88% | -0.0530 | 0.512 | 0.508 | PASS |
| all | MSFT | naive | 250 | 3.599 | 4.651 | 1.52% | +0.0000 | 0.000 | 0.552 | PASS |
| all | MSFT | ridge | 250 | 3.715 | 4.723 | 1.55% | -0.0154 | 0.468 | 0.552 | PASS |
| all | TSLA | naive | 250 | 5.395 | 7.117 | 3.27% | +0.0000 | 0.000 | 0.548 | FAIL |
| all | TSLA | ridge | 250 | 5.508 | 7.394 | 3.40% | -0.0389 | 0.492 | 0.548 | FAIL |
| all | XOM | naive | 250 | 1.175 | 1.535 | 1.58% | +0.0000 | 0.000 | 0.504 | PASS |
| all | XOM | ridge | 250 | 1.210 | 1.575 | 1.62% | -0.0257 | 0.496 | 0.504 | PASS |
