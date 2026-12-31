# Proposal: Homework 1, rebuilt and checked against what happened next

## The question

For five large stocks, how close are daily log returns to normal, and would a normal 30-day price simulation, the kind the homework asks for, have covered the prices that actually came?

## Where this starts

The homework asked for an exploratory analysis of five stocks' daily log returns from 2023 to 2025, summary statistics, histograms with a fitted normal, a 30-day price simulation under normal returns, and plots of the history with the simulated paths. My R script did all five. Reading it again, the simulation subtracts sigma squared over two from the mean of the log returns, but that mean is already the drift of log prices, so the paths drift down too fast. The printed output was not kept.

R is not installed on this machine, so the rebuild is in Python, and the R script is kept in `original_r/` for reference.

## Plan

1. Download the same data (AAPL, MSFT, NVDA, JPM, TSLA, the S&P 500 and the 13-week T-bill yield), 2023 to 2025.
2. Answer the five questions again with the drift corrected, and show what the error did.
3. Extension: score the 30-day simulation against reality. First the single forecast from the end of 2025 against the actual price 30 trading days later; then rolling forecasts every five trading days in 2024 and 2025, comparing the coverage of the normal model's 90% band with a bootstrap of the trailing year's returns.
4. Notebook, README, model card, research log and project page.

## Limits

Five hand-picked large caps. Rolling coverage uses overlapping 30-day windows, so its effective sample is smaller than the count of forecast dates.
