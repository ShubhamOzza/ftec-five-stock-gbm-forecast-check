# Research log

One entry per commit, newest last.

## 1. Record the homework inputs and pre-register the forecast check

Copied my submitted R script into `original_r/` unchanged and wrote `config.yaml`: the homework's stocks, dates,
horizon, 500 paths and seed, recorded after submission, and the extension (rolling 30-day forecasts, normal against
bootstrap) with five claims, committed before any of it ran. While reading the R script again I found that its
simulation subtracts sigma squared over two from the mean of log returns, which is already the log drift. R is not
installed here, so the rebuild is in Python. Wrote `docs/proposal.md`.

## 2. Rebuild the five questions, run the forecast check, write it up

Rebuilt Questions 1 to 5 in Python with the drift corrected, and ran the extension: 4 of 5 claims hold. The normal
90% band held the actual price 89.0% of the time over 500 rolling forecasts and the bootstrap 88.8%, so c4 (the
bootstrap does better) fails.

Mistakes and fixes along the way:

* My first comparison of the corrected and submitted drift drew different random numbers for each, so the gap between
  the two medians was partly noise. Both now use the same draws, and the ratio of medians equals exp(-30 s^2 / 2)
  exactly, which the notebook checks.
* A draft of the notebook said only NVDA had a drift different from zero. JPM's t-statistic is 2.38, so the text now
  reads the list from the results.
* I first read 89% as a clear shortfall against 90%. With overlapping 30-day windows only about 83 forecasts are
  independent, and the standard error is about 3.3 points, so the shortfall is noise. The standard error, the
  effective sample size, the S&P 500's move over the scored month, the drift t-statistics and the 30-day kurtosis
  implied by independent days were added after the first run and are labelled as such.
* The course's EDA lecture checks normality with Q-Q plots, Shapiro-Wilk and a Student-t fit, which my submission and
  my plan both left out. Added them to Question 3 after the first run. The course's own simulation code
  (`price = 100 * exp(cumsum(logr))`) confirms the drift fix.
* The figure that shows the paths had its history length and path sampling typed into the code and the title; both are
  now module constants recorded in `results.json`.

Wrote the notebook, README, project page, model card and portfolio card, all rendered from `reports/results.json`.
