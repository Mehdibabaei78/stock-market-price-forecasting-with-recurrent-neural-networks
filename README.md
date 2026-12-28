# پیش‌بینی قیمت سهام با شبکه‌های RNN و LSTM
# Stock Price Forecasting with RNN and LSTM

> پروژه پژوهشی/آموزشی — **توصیه سرمایه‌گذاری نیست.**
> Research/educational project — **not investment advice.**

پیش‌بینی قیمت بسته شدن روز بعد برای چند نماد سهام با استفاده از داده‌های روزانه، مقایسه یک RNN ساده (vanilla) با LSTM در شرایط کاملاً یکسان، و مقایسه هر دو با یک baseline ساده (naive: قیمت فردا = قیمت امروز).

Predicts next-day closing price from daily OHLCV for several tickers, compares a vanilla RNN with an LSTM under identical conditions, and always compares both with a naive baseline.

---

## قابلیت‌ها (Features)

- دانلود و کش داده از Yahoo Finance با `auto_adjust=True` (قیمت‌های تعدیل‌شده بابت تقسیم سود و اسپلیت) و گزارش کیفیت داده.
- ۱۳ ویژگی علّی (causal) در ۶ گروه: بازده، کندل، حجم، میانگین متحرک، مومنتوم، نوسان.
- تقسیم زمانی train/val/test بدون shuffle؛ scalerها فقط روی train fit می‌شوند.
- دو مدل RNN و LSTM با جستجوی تصادفی (۲۰ trial برای هر مدل و هر طول دنباله)، انتخاب روی validation، freeze کانفیگ نهایی.
- ارزیابی روی test: MAE/RMSE دلاری، RMSE درصد میانگین close، skill نسبت به naive، دقت جهت نسبت به always-up، تحلیل نوسان و استرس‌تست.
- CLI کامل، تست‌های آفلاین، گزارش و نمودارهای خودکار.

---

## معماری و مدل‌ها (Architecture and models)

- **Baselineها:** naive (r̂ = 0، قیمت = close_t) و Ridge (alpha=1.0) روی پنجره‌های flatten‌شده.
- **RNN/LSTM:** ورودی `(batch, L, 13)` → `nn.RNN`/`nn.LSTM` (hidden 32/64/128، ۱-۲ لایه، dropout 0/0.2/0.4 قبل از خروجی خطی) → head خطی اندازه ۱ (بازده scaled).
- Loss: MSE یا Huber؛ optimizer Adam؛ clip نرم گرادیان 1.0؛ early stopping (patience 10)؛ ReduceLROnPlateau؛ weight decay 0/1e-5/1e-4؛ batch 32/64/128.
- یک مدل pooled برای هر نوع (RNN یا LSTM) روی همه ۶ نماد.
- هدف: بازده لگاریتمی روز بعد `r = log(close_{t+1}/close_t)`؛ قیمت پیش‌بینی = `close_t * exp(r̂)`.

---

## ساختار پوشه‌ها (Project layout)

```text
configs/default.yaml      همه تنظیمات (نمادها، تاریخ‌ها، split، فضای جستجو، seedها)
data/raw/                 CSV خام کش‌شده + .meta.json (تاریخ دانلود، checksum)
data/processed/           ویژگی‌های هر نماد
src/data/                 دانلود، اعتبارسنجی، split
src/features/             اندیکاتورها، sequenceها، scalerها، prepare
src/models/               baselineها، RNN/LSTM، predict
src/train/                trainer، checkpoint، tune، final_train
src/eval/                 metrics، evaluate، volatility، plots، report
src/cli.py                رابط خط فرمان
tests/                    تست‌های آفلاین
artifacts/                scalerها، کانفیگ‌های freezeشده، لاگ tune، checkpointها
reports/                  گزارش کیفیت داده، جداول، نمودارها، report.md
docs/DECISIONS.md         تصمیمات و انحراف‌ها
```

---

## نصب (Setup)

Python 3.11 (تست‌شده با 3.11.15). CPU کافی است؛ اگر PyTorch GPU ببیند از آن استفاده می‌کند.

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows (Git Bash); لینوکس/مک: source .venv/bin/activate
pip install -r requirements.txt
```

نسخه‌های pinned: torch 2.5.1, numpy 2.0.2, pandas 2.2.3, scikit-learn 1.6.0, yfinance 1.9.0, matplotlib 3.11.2, PyYAML 6.0.3, requests 2.32.4, pytest 8.3.4.

---

## دستورها (Commands)

همه دستورها `--config configs/default.yaml` می‌گیرند (پیش‌فرض) و می‌توان `--tickers AAPL,MSFT`، `--start`، `--end`، `--model rnn|lstm|ridge|naive` و `--seq-len 20` را override کرد.

| دستور | کار |
| --- | --- |
| `python -m src.cli download [--refresh]` | دانلود OHLCV روزانه از Yahoo، کش CSV + SHA-256 در `data/raw/`، اعتبارسنجی و نوشتن `reports/data_quality.md`. اجرای مجدد cache را می‌خواند. |
| `python -m src.cli prepare` | محاسبه ۱۳ ویژگی برای هر نماد، نوشتن `data/processed/features_*.csv`، fit scalerهای train-only در `artifacts/scalers/`. |
| `python -m src.cli tune` | جستجوی تصادفی: ۲۰ trial برای هر مدل (rnn, lstm) و هر طول دنباله (10, 20, 60)، ablation روی validation، مقایسه طول‌ها، freeze کانفیگ نهایی در `artifacts/configs/final_configs.json`. گزینه‌ها: `--n-trials`، `--seq-lens 10,20,60`، `--max-epochs`، `--jobs 5 --threads-per-job 4`. |
| `python -m src.cli train` | آموزش مجدد هر setup freezeشده با ۵ seed. Checkpointها و historyها در `artifacts/models/{model}_L{L}/`. |
| `python -m src.cli evaluate` | بارگذاری مدل‌های ذخیره‌شده، ارزیابی روی test (MAE, RMSE $، RMSE %، skill، دقت جهت)، baselineها، رژیم‌های نوسان، استرس‌تست، نمودارها و نوشتن `reports/report.md`. |
| `python -m src.cli predict` | پیش‌بینی قیمت بسته شدن روز بعد از مدل‌های ذخیره‌شده برای نمادهای کانفیگ (آخرین روز کش‌شده به عنوان روز t). خروجی `reports/predictions.csv`. |
| `python -m pytest -q` | تست‌های واحد آفلاین روی fixtureهای کوچک. |

### بازسازی کامل (Full rebuild)

```bash
python -m src.cli download
python -m src.cli prepare
python -m src.cli tune --jobs 5 --threads-per-job 4
python -m src.cli train
python -m src.cli evaluate
python -m src.cli predict
python -m pytest -q
```

Tuning روی CPU طول می‌کشد (حدود ۳۰-۴۵ دقیقه با ۵ worker روی ماشین ۲۰-thread)؛ بقیه مراحل چند ثانیه تا چند دقیقه.

---

## تست‌ها (Tests)

```bash
python -m pytest -q
```

۳۶ تست آفلاین (leakage، alignment، شکل sequence، metric، reproducibility). همه باید pass شوند.

---

## نتایج ارزیابی (Evaluation results)

خلاصه از `reports/report.md` (test 2024-2025، ۵۰۲ تاریخ × ۶ نماد، میانگین ۵ seed):

- میانگین RMSE روی نمادها: naive $4.440، RNN $4.450، LSTM $4.435.
- بهترین مدل عصبی از نظر RMSE میانگین: **LSTM روی KO** (RMSE $0.618، skill -0.0003 نسبت به naive).
- RMSE < $5: PASS برای LSTM (AAPL, JPM, KO, XOM) و RNN (AAPL, JPM, KO, XOM)؛ FAIL برای MSFT و TSLA (قیمت بالا/نوسان زیاد).
- skill > 0 (بهتر از naive) فقط در ۴ مورد از ۱۲: LSTM روی AAPL (+0.0091)، JPM (+0.0046)، MSFT (+0.0009)، XOM (+0.0020).

بهترین مدل عصبی به ازای هر نماد (میانگین ۵ seed):

| نماد | مدل | RMSE $ | RMSE<$5 | skill |
| --- | --- | ---: | --- | ---: |
| AAPL | LSTM | 3.621 ±0.023 | PASS | +0.0091 |
| JPM | LSTM | 3.536 ±0.009 | PASS | +0.0046 |
| KO | LSTM | 0.618 ±0.001 | PASS | -0.0003 |
| MSFT | LSTM | 5.861 ±0.003 | FAIL | +0.0009 |
| TSLA | RNN | 11.546 ±0.026 | FAIL | -0.0015 |
| XOM | LSTM | 1.416 ±0.002 | PASS | +0.0020 |

---

## نمودارها (Figures)

بعد از `evaluate`، ۱۶ نمودار در `reports/figures/` تولید می‌شوند:
- `reports/figures/{TICKER}_price.png` — قیمت واقعی vs پیش‌بینی
- `reports/figures/{TICKER}_residuals.png` — باقیمانده‌ها
- `reports/figures/learning_curves_{rnn,lstm}.png`، `loss_curves_{rnn,lstm}.png`

(این پوشه generated است و در git ignore شده؛ با اجرای `evaluate` تولید می‌شود.)

---

## تصمیمات و انحراف‌ها (Decisions)

همه تصمیمات و انحراف‌ها در `docs/DECISIONS.md` ثبت شده‌اند (از جمله استفاده از CPU به‌جای CUDA، resume در آموزش، اصلاح انتخاب best model در report).

---

## مجوز (License)

MIT — Copyright (c) 2026 Mehdi Babaei. فایل `LICENSE` را ببینید.

---

## سازنده (Author)

- **مهدی بابایی (Mehdi Babaei)**
- ایمیل: mehdibabaei1378@gmail.com
- LinkedIn: https://www.linkedin.com/in/mahdi-babaei-b80295456/
- GitHub: https://github.com/Mehdibabaei78
- GitLab: https://gitlab.com/mehdibabaei1378

---

> **هشدار:** این پروژه توصیه سرمایه‌گذاری نیست. خروجی آن پیشنهاد خرید یا فروش هیچ اوراقی نیست.
