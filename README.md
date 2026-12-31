# Are five stocks' daily returns normal, and would a normal 30-day simulation have covered what came next?

Homework 1 of Finance with R (UT Dallas MS FinTech, Spring 2026) asks for five stocks' daily log returns from 2023 to
2025, their summary statistics and histograms, and a 30-day price simulation that assumes normal returns. I rebuilt my
submitted R script in Python, fixed a drift error in its simulation, and then scored the simulation against the prices
that actually came: once from the end of 2025 and 500 times on a rolling basis.

Full write-up with every table and chart: [`notebooks/Five_Stock_GBM_Forecast_Check.ipynb`](notebooks/Five_Stock_GBM_Forecast_Check.ipynb)
(project page: [shubhamozza.github.io/ftec-five-stock-gbm-forecast-check](https://shubhamozza.github.io/ftec-five-stock-gbm-forecast-check/)).

## The story in one minute

1. AAPL, MSFT, NVDA, JPM and TSLA, 751 trading days from 2023-01-03 to
   2025-12-30, with the S&P 500 and the 13-week T-bill yield as the brief asks.
2. Daily log returns are not normal. Jarque-Bera and Shapiro-Wilk reject for every stock, kurtosis runs from
   6.3 to 14.2 (3 for a normal), and extreme days come
   3.5 to 7.4 times as often as a normal allows.
   A Student-t with 3.3 to 5.0 degrees of freedom fits far better.
3. My R script subtracted sigma squared over two from the mean of log returns, which is already the log drift. The
   course's own lecture code does not. The error is 0.4% of AAPL's 30-day price
   and 2.1% of TSLA's.
4. The homework's own forecast, scored on 2026-02-12: the actual price fell inside the 90%
   band for 4 of 5 stocks (MSFT missed) and below the median for all
   5.
5. Rolling forecasts in 2024 and 2025: the normal 90% band held the price 89.0% of the
   time and a bootstrap of real past returns 88.8%. With overlapping windows the standard
   error is about 3.3%, so both are on target.

In plain terms: the normal model is wrong for one day and nearly right for 30, because 30 daily returns added together
are much closer to normal than any one of them.

## What I changed from my submitted R script

| | Submitted R script (`original_r/`) | This version | Why |
|---|---|---|---|
| Language | R (tidyquant, moments, ggplot2) | Python (yfinance, scipy, matplotlib) | R is not installed here; the R file is kept unchanged |
| Simulation drift | mean of log returns minus sigma squared over two | mean of log returns | that mean is already the log drift; the course code uses it as is |
| Normality | histogram and fitted curve | also Jarque-Bera, Shapiro-Wilk, Q-Q plots, Student-t fit | the EDA lecture's tools |
| Scoring the forecast | not asked | single and rolling forecasts against real prices | a band is only useful if it holds the price as often as it says |
| Alternative model | none | bootstrap of the trailing year's returns | the usual fix for fat tails, tested against the normal |

## Results

The four statistics of Question 2, with the normality checks:

| Ticker | Mean | Std dev | Skewness | Kurtosis | Annual vol | Jarque-Bera p | Days beyond 3 sd |
|---|---|---|---|---|---|---|---|
| AAPL | 0.106% | 1.60% | 0.50 | 14.21 | 25.5% | 0.0e+00 | 1.5% |
| MSFT | 0.098% | 1.46% | 0.33 | 7.53 | 23.1% | 4.6e-143 | 0.9% |
| NVDA | 0.343% | 3.13% | 0.40 | 9.54 | 49.6% | 2.9e-295 | 1.2% |
| JPM | 0.126% | 1.45% | -0.12 | 11.66 | 23.1% | 0.0e+00 | 2.0% |
| TSLA | 0.191% | 3.75% | 0.23 | 6.29 | 59.6% | 1.0e-75 | 1.1% |
| ^GSPC | 0.079% | 0.95% | 0.32 | 17.16 | 15.0% | 0.0e+00 | 0.9% |

![Histograms with the fitted normal](figures/fig2_histograms.png)

![Q-Q plots against the normal and a fitted Student-t](figures/fig5_qq.png)

The 30-day simulation from the last 2025 close, and the actual price 30 trading days later:

| Ticker | Last close 2025 | Median in 30 days | Median, submitted drift | 90% band | Actual | Inside |
|---|---|---|---|---|---|---|
| AAPL | 272.13 | 278.61 | 277.53 | 241.54 to 327.10 | 261.07 | yes |
| MSFT | 483.47 | 497.17 | 495.59 | 434.96 to 564.54 | 398.54 | no |
| NVDA | 186.80 | 208.00 | 204.97 | 155.10 to 277.26 | 186.21 | yes |
| JPM | 317.31 | 329.80 | 328.76 | 288.98 to 372.65 | 298.26 | yes |
| TSLA | 454.43 | 487.12 | 476.93 | 347.29 to 667.36 | 417.07 | yes |

![Simulated paths and what happened](figures/fig3_paths_and_outcome.png)

Rolling coverage of the 90% band, 100 forecast dates every
5 trading days:

| Ticker | Normal band coverage | Bootstrap band coverage |
|---|---|---|
| AAPL | 86.0% | 85.0% |
| JPM | 92.0% | 92.0% |
| MSFT | 87.0% | 88.0% |
| NVDA | 92.0% | 91.0% |
| TSLA | 88.0% | 88.0% |
| All | 89.0% | 88.8% |

![Where the actual price landed](figures/fig4_calibration.png)

## Claims written down before the check ran

Each claim was committed in `config.yaml` before the extension ran. 4 of
5 hold.

| Claim | Statement | Blind | Result |
|---|---|---|---|
| c1 | Every stock's daily log returns reject normality (Jarque-Bera p below 0.01) | yes | holds |
| c2 | Every stock's excess kurtosis is above 1 | yes | holds |
| c3 | Pooled over stocks and forecast dates, the normal model's 90% band covers the realised 30-day price less than 90% of the time | yes | holds |
| c4 | The bootstrap band's coverage is closer to 90% than the normal band's | yes | fails |
| c5 | The realised price 30 trading days after the window falls inside the homework's simulated 90% band for at least 4 of the 5 stocks | yes | holds |

c3 holds, but the normal band's coverage is only -0.3 standard errors from 90%, which is
noise. c4 fails: at 30 days the
bootstrap's fat daily tails wash out just as the normal's thin ones do.

## Splits

There is no fitted model to train. Each rolling forecast uses only the 252 trading days
before its date and is scored on the price 30 trading days later, so no forecast sees its own
outcome.

## What is in this repo

| Path | What it is |
|---|---|
| `notebooks/Five_Stock_GBM_Forecast_Check.ipynb` | the write-up, executed, with checks against the stored results |
| `src/gbm/` | data download, simulation, the five questions and the forecast check (`run_all`), figures |
| `config.yaml` | stocks, dates, simulation settings, the extension and the pre-registered claims |
| `reports/results.json` | every number in this README, the notebook and the project page |
| `reports/rolling_forecasts.csv` | each rolling forecast and the percentile the actual price landed at |
| `figures/` | the five figures (copied to `docs/figures/`) |
| `original_r/` | my submitted R script, unchanged |
| `docs/proposal.md`, `HISTORY.md` | the plan written before the extension, and the research log |
| `tools/` | renders this README and the docs page, writes the notebook and the portfolio card |
| `tests/` | simulation checks, results checks, document sync |

## Reproducing it

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m gbm.run_all     # downloads into data/ on the first run
python tools/render.py && python tools/make_notebook.py
cd notebooks && python -m jupyter nbconvert --to notebook --execute --inplace Five_Stock_GBM_Forecast_Check.ipynb && cd ..
python -m pytest -q
```

Prices come from Yahoo Finance and are downloaded by code into `data/`, which is not committed. A later download can
differ slightly because Yahoo adjusts past prices for new dividends. The seeds are in `config.yaml`.

## Method and limits

* Normal model: daily log returns drawn from a normal with the sample mean and standard deviation, summed and
  exponentiated. Bootstrap: 30 daily log returns drawn with replacement from the trailing 252.
* A forecast is scored by the percentile of the simulated 30-day prices at which the actual price lands; a calibrated
  model gives evenly spread percentiles (Diebold, Gunther and Tay, 1998).
* The 30-day windows overlap, so about 83 of the 500 forecasts are
  independent, fewer still since the five stocks are correlated.
* Five large stocks chosen by hand, all with positive returns over 2023 to 2025. Two years of rolling forecasts is a
  short record for rare large moves.

## References

* Brooks, C. (2019). Introductory Econometrics for Finance, 4th ed. Cambridge University Press.
* Cont, R. (2001). Empirical properties of asset returns: stylized facts and statistical issues. Quantitative Finance 1(2), 223-236.
* Diebold, F. X., Gunther, T. A. and Tay, A. S. (1998). Evaluating density forecasts with applications to financial risk management. International Economic Review 39(4), 863-883.
* Efron, B. (1979). Bootstrap methods: another look at the jackknife. Annals of Statistics 7(1), 1-26.
* Jarque, C. M. and Bera, A. K. (1987). A test for normality of observations and regression residuals. International Statistical Review 55(2), 163-172.
* Mandelbrot, B. (1963). The variation of certain speculative prices. Journal of Business 36(4), 394-419.
