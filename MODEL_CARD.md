# Model card: 30-day price simulation under normal log returns

## What it is

A Monte Carlo simulation of a stock's price 30 trading days ahead. Daily log returns are drawn from a normal
distribution with the mean and standard deviation of past daily log returns, added up and exponentiated
(geometric Brownian motion in discrete steps). A bootstrap variant draws the 30 daily returns with replacement from the
trailing 252 days instead.

## Intended use

Coursework: answering Homework 1 of Finance with R and checking how well the homework's model covers real prices. It is
not a trading or risk tool.

## Data

Adjusted daily closes from Yahoo Finance for AAPL, MSFT, NVDA, JPM and TSLA, with the S&P 500 and the 13-week T-bill
yield, 2023-01-03 to 2025-12-30 for the homework and up to March 2026 to score forecasts. Downloaded by code; not
redistributed.

## Evaluation

* The homework's single forecast from the last close of 2025, scored on the 30th trading day after.
* Rolling forecasts every 5 trading days in 2024 and 2025, each fitted to the trailing 252 days: coverage of the 90%
  band and the percentile at which the actual price landed. The numbers are in `reports/results.json` and the README.

## Limits

* Daily returns are fat-tailed and their volatility clusters; the normal model ignores both. Over 30 days the band was
  still close to its stated coverage in this sample, but a period with more large moves could break it.
* The drift is estimated from three years and is uncertain; for most stocks it is not distinguishable from zero.
* Five large US stocks chosen by hand; the rolling windows overlap, so the effective sample is small.

## Author

Shubham Oza, MS FinTech, UT Dallas.
