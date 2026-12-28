## Stress test: shocked input returns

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
