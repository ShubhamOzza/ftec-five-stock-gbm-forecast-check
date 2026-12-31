# Are five stocks' daily returns normal, and would a normal 30-day simulation have covered what came next?

Homework 1 of Finance with R (UT Dallas MS FinTech, Spring 2026) asks for five stocks' daily log returns from 2023 to
2025, their summary statistics and histograms, and a 30-day price simulation that assumes normal returns. I rebuilt my
submitted R script in Python, fixed a drift error in its simulation, and then scored the simulation against the prices
that actually came: once from the end of 2025 and {{results.rolling.n:,}} times on a rolling basis.

Full write-up with every table and chart: [`notebooks/Five_Stock_GBM_Forecast_Check.ipynb`](notebooks/Five_Stock_GBM_Forecast_Check.ipynb)
(project page: [shubhamozza.github.io/ftec-five-stock-gbm-forecast-check](https://shubhamozza.github.io/ftec-five-stock-gbm-forecast-check/)).

## The story in one minute

1. AAPL, MSFT, NVDA, JPM and TSLA, {{results.data.n_days}} trading days from {{results.data.first}} to
   {{results.data.last}}, with the S&P 500 and the 13-week T-bill yield as the brief asks.
2. Daily log returns are not normal. Jarque-Bera and Shapiro-Wilk reject for every stock, kurtosis runs from
   {{results.stats.TSLA.kurtosis:.1f}} to {{results.stats.AAPL.kurtosis:.1f}} (3 for a normal), and extreme days come
   {{results.prose.beyond3_ratio_min:.1f}} to {{results.prose.beyond3_ratio_max:.1f}} times as often as a normal allows.
   A Student-t with {{results.prose.t_df_min:.1f}} to {{results.prose.t_df_max:.1f}} degrees of freedom fits far better.
3. My R script subtracted sigma squared over two from the mean of log returns, which is already the log drift. The
   course's own lecture code does not. The error is {{results.single.AAPL.drift_gap_30d:.1%}} of AAPL's 30-day price
   and {{results.single.TSLA.drift_gap_30d:.1%}} of TSLA's.
4. The homework's own forecast, scored on {{results.single.AAPL.realised_date}}: the actual price fell inside the 90%
   band for {{results.prose.n_inside}} of 5 stocks (MSFT missed) and below the median for all
   {{results.prose.n_below_median}}.
5. Rolling forecasts in 2024 and 2025: the normal 90% band held the price {{results.rolling.cover_normal:.1%}} of the
   time and a bootstrap of real past returns {{results.rolling.cover_boot:.1%}}. With overlapping windows the standard
   error is about {{results.rolling.se_cover:.1%}}, so both are on target.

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

{{table:stats}}

![Histograms with the fitted normal](figures/fig2_histograms.png)

![Q-Q plots against the normal and a fitted Student-t](figures/fig5_qq.png)

The 30-day simulation from the last 2025 close, and the actual price 30 trading days later:

{{table:single}}

![Simulated paths and what happened](figures/fig3_paths_and_outcome.png)

Rolling coverage of the 90% band, {{results.rolling.n_origins}} forecast dates every
{{config.extension.rolling.every}} trading days:

{{table:rolling}}

![Where the actual price landed](figures/fig4_calibration.png)

## Claims written down before the check ran

Each claim was committed in `config.yaml` before the extension ran. {{results.prose.n_hold}} of
{{results.prose.n_claims}} hold.

{{table:claims}}

c3 holds, but the normal band's coverage is only {{results.rolling.z_normal:.1f}} standard errors from 90%, which is
noise. c4 fails: at 30 days the
bootstrap's fat daily tails wash out just as the normal's thin ones do.

## Splits

There is no fitted model to train. Each rolling forecast uses only the {{config.extension.rolling.window}} trading days
before its date and is scored on the price {{config.homework.horizon}} trading days later, so no forecast sees its own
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
* The 30-day windows overlap, so about {{results.rolling.n_eff_total:.0f}} of the {{results.rolling.n:,}} forecasts are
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
