# Data quality report

Source: Yahoo Finance via `yfinance`, `auto_adjust=True` (split- and dividend-adjusted OHLC prices).

| Ticker | Downloaded (UTC) | Requested range | Rows | SHA-256 |
| --- | --- | --- | ---: | --- |
| AAPL | 2026-12-28T09:15:40+00:00 | 2015-01-01 .. 2025-12-31 | 2766 | `42e7deb6f7b72a77…` |
| MSFT | 2026-12-28T09:15:41+00:00 | 2015-01-01 .. 2025-12-31 | 2766 | `40800f39013ed706…` |
| JPM | 2026-12-28T09:15:43+00:00 | 2015-01-01 .. 2025-12-31 | 2766 | `263ff90b4e3c7341…` |
| KO | 2026-12-28T09:15:44+00:00 | 2015-01-01 .. 2025-12-31 | 2766 | `a7bc92cc7d1b1e11…` |
| XOM | 2026-12-28T09:15:45+00:00 | 2015-01-01 .. 2025-12-31 | 2766 | `ff7d42fca1b7d39e…` |
| TSLA | 2026-12-28T09:15:47+00:00 | 2015-01-01 .. 2025-12-31 | 2766 | `dcd6ca00eb80132e…` |

Checks: sorted unique dates, positive prices, `low <= open, close <= high` (tolerance from config), volume `>= 0`, missing business days (Mon-Fri, including exchange holidays). Gaps are reported only; no rows are back-filled.

| Ticker | Rows | First | Last | Dup dates | Unsorted | NaN | Non-positive prices | OHLC violations | Zero volume | Missing business days | Status |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| AAPL | 2766 | 2015-01-02 | 2025-12-31 | 0 | 0 | 0 | 0 | 0 | 0 | 103 | PASS |
| MSFT | 2766 | 2015-01-02 | 2025-12-31 | 0 | 0 | 0 | 0 | 0 | 0 | 103 | PASS |
| JPM | 2766 | 2015-01-02 | 2025-12-31 | 0 | 0 | 0 | 0 | 0 | 0 | 103 | PASS |
| KO | 2766 | 2015-01-02 | 2025-12-31 | 0 | 0 | 0 | 0 | 0 | 0 | 103 | PASS |
| XOM | 2766 | 2015-01-02 | 2025-12-31 | 0 | 0 | 0 | 0 | 0 | 0 | 103 | PASS |
| TSLA | 2766 | 2015-01-02 | 2025-12-31 | 0 | 0 | 0 | 0 | 0 | 0 | 103 | PASS |

## Gaps

- **AAPL**: 103 missing business days (103 single-day gaps, 0 longer gaps).
- **MSFT**: 103 missing business days (103 single-day gaps, 0 longer gaps).
- **JPM**: 103 missing business days (103 single-day gaps, 0 longer gaps).
- **KO**: 103 missing business days (103 single-day gaps, 0 longer gaps).
- **XOM**: 103 missing business days (103 single-day gaps, 0 longer gaps).
- **TSLA**: 103 missing business days (103 single-day gaps, 0 longer gaps).
