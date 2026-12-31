"""Write notebooks/Five_Stock_GBM_Forecast_Check.ipynb (executed afterwards with nbconvert).

The notebook reloads the prices, recomputes the statistics, one simulation and the rolling coverage, and checks each
against reports/results.json. Prose numbers are {{tokens}} rendered by tools/render.py.

    python tools/make_notebook.py           write the notebook
    python tools/make_notebook.py --check   exit 1 if the notebook's text is out of date (used by the tests)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from render import load_context, render_text  # noqa: E402

OUT = ROOT / "notebooks" / "Five_Stock_GBM_Forecast_Check.ipynb"

CELLS = [
("md", """# Are five stocks' daily returns normal, and would a normal 30-day simulation have covered what came next?

Homework 1 of Finance with R (UT Dallas MS FinTech, Spring 2026) asks for five stocks' daily log returns from 2023 to
2025: an exploratory analysis, four summary statistics, histograms with a fitted normal, a 30-day price simulation that
assumes normal returns, and a plot of the history with the simulated paths. This notebook rebuilds my submitted R
script in Python, fixes a drift error I found in it, and then does what the homework could not: it scores the 30-day
simulation against the prices that actually came.

Short version. Daily returns are far from normal: every stock rejects normality and the kurtosis runs from
{{results.stats.TSLA.kurtosis:.1f}} to {{results.stats.AAPL.kurtosis:.1f}}, against 3 for a normal. Yet a normal 30-day
simulation is close to right. Over {{results.rolling.n:,}} rolling forecasts its 90% band held the actual price
{{results.rolling.cover_normal:.1%}} of the time, and resampling real past returns instead did no better
({{results.rolling.cover_boot:.1%}}). Thirty days of returns added together are much closer to normal than one day.

Main results.

* {{results.data.n_days}} trading days, {{results.data.first}} to {{results.data.last}}, for AAPL, MSFT, NVDA, JPM and
  TSLA, with the S&P 500 and the 13-week T-bill yield.
* Jarque-Bera rejects normality for all five stocks; each has {{results.prose.beyond3_min:.1%}} to
  {{results.prose.beyond3_max:.1%}} of days beyond three standard deviations, where a normal gives
  {{results.prose.normal_3sd:.2%}}.
* The submitted script subtracts sigma squared over two from a mean that is already a log drift. With the same random
  draws the error lowers TSLA's median 30-day price from {{results.single.TSLA.median_fix:.2f}} to
  {{results.single.TSLA.median_submitted:.2f}}.
* The simulation from the last 2025 close, scored on {{results.single.AAPL.realised_date}}: the actual price fell
  inside the 90% band for {{results.prose.n_inside}} of 5 stocks, and below the median for {{results.prose.n_below_median}}
  of 5.
* {{results.prose.n_hold}} of the {{results.prose.n_claims}} claims I registered before running the check hold."""),

("md", """## 0. Setup

The code is in `src/gbm/`. `python -m gbm.run_all` downloads the prices, answers the five questions, runs the forecast
check and writes `reports/results.json` and the figures. This cell loads the settings and the stored results and
defines three helpers: a stored table, a stored figure, and a check that a number computed here equals the stored
one."""),

("code", """import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from IPython.display import Image, display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
from gbm import sim
from gbm.config import load_config
from gbm.data import prices

cfg = load_config()
res = json.loads((ROOT / "reports" / "results.json").read_text(encoding="utf-8"))
D, HW, EX = cfg["data"], cfg["homework"], cfg["extension"]
STOCKS = D["stocks"]
pd.set_option("display.width", 160)

def tab(name):
    t = res["tables"][name]
    return pd.DataFrame(t["rows"], columns=t["columns"])

def fig(key):
    display(Image(str(ROOT / res["figures"][key])))

def check(name, here, stored, tol=1e-9):
    assert abs(here - stored) <= tol * max(1.0, abs(stored)), (name, here, stored)
    print(f"{name}: {here:.6g}, same as stored")"""),

("md", """## 1. The assignment, and where I left off

The brief, in my words. Pick five stocks and download their daily prices from 2023-01-01 to 2025-12-31 with
tidyquant, together with the S&P 500 (`^GSPC`) and the 13-week T-bill yield (`^IRX`). Then

1. explore the five stocks' daily log returns;
2. compute the mean, standard deviation, skewness and kurtosis of each;
3. plot each stock's histogram and fit a normal distribution to it;
4. take the last close as today's price, assume normal returns and simulate the next 30 days;
5. plot each stock's price history with the simulated prices.

The rubric grades the R code itself: organisation, names, comments, layout, clarity.

My submitted script (`original_r/ShubhamOza_HW1.R`, unchanged) picked {{config.data.stocks.0}}, {{config.data.stocks.1}},
{{config.data.stocks.2}}, {{config.data.stocks.3}} and {{config.data.stocks.4}}, answered all five questions and drew
{{targets.submitted.paths}} paths per stock with seed {{targets.submitted.seed}}. Its printed output was not kept, so
there are no submitted numbers to compare against, only the code. Reading it again I found one error. Its simulation
function is

    drift = (mu - 0.5 * sigma^2) * dt

with `mu` the mean of daily log returns. That correction belongs to a mean of simple returns. The mean of log returns
is already the drift of the log price, so the script subtracts sigma squared over two a second time and every path
drifts too low. R is not installed on this machine, so the rebuild is in Python. This is what changed:"""),

("md", """| | Submitted R script | This version | Why |
|---|---|---|---|
| Language | R (tidyquant, moments, ggplot2) | Python (yfinance, scipy, matplotlib) | R is not installed here; the R file is kept as it was |
| Simulation drift | mean of log returns minus sigma squared over two | mean of log returns | the mean of log returns is already the log drift |
| Normality | histogram and fitted curve | also Jarque-Bera, Shapiro-Wilk, Q-Q plots, a fitted Student-t and the share of days beyond 3 sd | the EDA lecture's tools; a picture alone cannot say how far from normal |
| Was the simulation right? | not asked | the single forecast and {{results.rolling.n:,}} rolling forecasts scored against real prices | a band is only useful if it holds the price as often as it claims |
| Alternative model | none | bootstrap of the trailing year's returns | the obvious fix for fat tails, tested against the normal |
| Claims | none | {{results.prose.n_claims}} written in `config.yaml` and committed before the check ran | so the check cannot be tuned to the answer |"""),

("md", """## 2. The data

`gbm.data.prices` downloads adjusted closes from Yahoo Finance and keeps a copy in `data/prices.csv`. The homework
window ends on 2025-12-31 with that day excluded, as tidyquant's `to` does. The months after it, up to
{{config.data.after_end}}, are used only to score the forecasts. Log returns are `log(P_t / P_t-1)`; dropping the
first day leaves one return fewer than prices."""),

("code", """px_all = prices(cfg)
px = px_all[px_all.index < pd.Timestamp(D["end"])].dropna()
lr = np.log(px[STOCKS + [D["market"]]]).diff().dropna()
check("trading days", len(px), res["data"]["n_days"])
print(px.index[0].date(), "to", px.index[-1].date(), "|", len(lr), "daily log returns per stock")
print("missing values in the window:", int(px_all[px_all.index < pd.Timestamp(D["end"])].isna().sum().sum()))
px.tail(3).round(2)"""),

("md", """The window has {{results.data.n_days}} trading days with nothing missing. The T-bill column is an annual yield in
percent, not a price: it averaged {{results.data.tbill_mean:.2f}}% over the three years and ended at
{{results.data.tbill_last:.2f}}%. The homework asks to merge it but never uses it, and neither do I beyond this
line."""),

("md", """## 3. Question 1: exploring the log returns

I plot each stock's daily log returns over the three years and look at how the stocks move together: the correlation
matrix and each stock's beta against the S&P 500 (covariance with the index over the index's variance)."""),

("code", """fig("returns")
print("correlation of daily log returns")
display(lr[STOCKS].corr().round(2))
print("beta against the S&P 500")
pd.Series(res["beta"]).round(2).to_frame("beta").T"""),

("md", """Returns hover around zero with calm stretches and bursts, the volatility clustering that a normal model with one
fixed sigma leaves out. Every pair moves together, from {{results.prose.corr_min:.2f}} ({{results.prose.corr_min_pair}})
to {{results.prose.corr_max:.2f}} ({{results.prose.corr_max_pair}}). NVDA and TSLA move about twice as much as the index
(betas {{results.beta.NVDA:.2f}} and {{results.beta.TSLA:.2f}}), and JPM a little less ({{results.beta.JPM:.2f}}). The
correlations matter later: five forecasts made on the same day are not five independent tests."""),

("md", """## 4. Question 2: the four summary statistics

I compute the mean, standard deviation, skewness and kurtosis of each stock's daily log returns. Kurtosis here is the
plain kind, where a normal gives 3, the same definition as `moments::kurtosis` in the R script; skewness uses the same
uncorrected formula as `moments::skewness`. I add the annualised volatility, the Jarque-Bera p-value and the share of
days more than three standard deviations from the mean. The check confirms the notebook gets the stored kurtosis."""),

("code", """here = pd.DataFrame({t: {"mean": lr[t].mean(), "sd": lr[t].std(ddof=1), "skew": stats.skew(lr[t]),
                         "kurtosis": stats.kurtosis(lr[t], fisher=False)} for t in STOCKS}).T
for t in STOCKS:
    check(f"{t} kurtosis", here.loc[t, "kurtosis"], res["stats"][t]["kurtosis"])
tab("stats")"""),

("md", """Every kurtosis is well above 3: {{results.prose.max_kurt_ticker}} has the fattest tails
({{results.stats.AAPL.kurtosis:.1f}}) and {{results.prose.min_kurt_ticker}} the thinnest
({{results.stats.TSLA.kurtosis:.1f}}). TSLA is the most volatile stock ({{results.stats.TSLA.ann_vol:.0%}} a year) but
not the most fat-tailed one; its moves are large every day rather than rare and huge. Skewness is small and mostly
positive, so the problem is the tails, not lopsidedness. The means look tiny, but NVDA's
{{results.stats.NVDA.mean:.3%}} a day is {{results.stats.NVDA.ann_return:.0%}} a year in log terms."""),

("md", """## 5. Question 3: histograms with a fitted normal

Each histogram is drawn as a density with the normal curve that has the same mean and standard deviation. Jarque-Bera
turns the gap between them into a test: it combines skewness and excess kurtosis, and under normality it follows a
chi-squared with 2 degrees of freedom."""),

("code", """fig("hists")
pd.DataFrame({t: {"Jarque-Bera": stats.jarque_bera(lr[t]).statistic, "p-value": stats.jarque_bera(lr[t]).pvalue}
              for t in STOCKS}).T"""),

("md", """The shape is the same for all five: a taller, narrower middle than the normal curve, thin shoulders and tails that
reach further. Jarque-Bera rejects normality for every stock at any usual level. In counts, between
{{results.prose.beyond3_min:.1%}} and {{results.prose.beyond3_max:.1%}} of days ({{results.prose.beyond3_max_ticker}}
the most) land beyond three standard deviations, where the normal allows {{results.prose.normal_3sd:.2%}}. For one
day's return, the normal model underestimates extreme days by a factor of {{results.prose.beyond3_ratio_min:.1f}} to
{{results.prose.beyond3_ratio_max:.1f}}."""),

("md", """The EDA lecture adds two more checks: a Q-Q plot, which sets the sorted returns against the quantiles a
distribution predicts, and the Shapiro-Wilk test. It also suggests trying a Student-t, which has fatter tails than the
normal and one extra parameter, the degrees of freedom. The lecture compares t Q-Q plots for a few hand-picked degrees
of freedom; I fit them by maximum likelihood instead and draw the Q-Q plot against both distributions. Each t quantile
is scaled to unit variance so both rows share one axis."""),

("code", """fig("qq")
pd.DataFrame({t: {"Shapiro-Wilk p": res["stats"][t]["shapiro_p"], "t degrees of freedom": res["stats"][t]["t_df"],
                  "log-likelihood gain of t over normal": res["stats"][t]["t_loglik_gain"]} for t in STOCKS}).T"""),

("md", """Against the normal, every stock's points bend away from the line at both ends, the lecture's sign of heavy
tails. Shapiro-Wilk agrees with Jarque-Bera and rejects for {{results.prose.n_shapiro_reject}} of 5 at 1%. The fitted t
has between {{results.prose.t_df_min:.1f}} and {{results.prose.t_df_max:.1f}} degrees of freedom (a normal is the limit
of infinitely many), and its points stay on the line except for the most extreme few days. It also fits better by
log-likelihood for every stock. For one day's return the t is the better model; whether that matters over 30 days is
the question of section 9."""),

("md", """## 6. Question 4: simulating the next 30 days

If the daily log return is normal with mean `m` and standard deviation `s`, the price after `n` days is

    S_n = S_0 * exp(m * n + s * (Z_1 + ... + Z_n)),   Z_i standard normal

which is geometric Brownian motion in discrete steps. The `mu - sigma^2 / 2` term of the textbook formula appears when
`mu` is the expected simple return; here `m` is estimated straight from log returns, so no correction is needed. The course's own
code builds prices the same way: `price = 100 * exp(cumsum(logr))` with `logr` drawn from `rnorm` (the R basics
lecture, slide 29), and the hedge fund example in the EDA lecture adds normal log returns to `log(1e6)` with no
correction either. I simulate
{{config.homework.paths}} paths of {{config.homework.horizon}} trading days per stock from the last close, seed
{{config.homework.seed}}, once with the corrected drift and once with the submitted one. Both use the same random draws,
so the difference between them is the drift alone. The check rebuilds AAPL's paths here."""),

("code", """t, k = STOCKS[0], 0
s0, m, s = float(px[t].iloc[-1]), res["stats"][t]["mean"], res["stats"][t]["sd"]
fix = sim.normal_paths(s0, m, s, HW["horizon"], HW["paths"], np.random.default_rng(HW["seed"] + k), True)
sub = sim.normal_paths(s0, m, s, HW["horizon"], HW["paths"], np.random.default_rng(HW["seed"] + k), False)
check(f"{t} median, corrected drift", np.median(fix[:, -1]), res["single"][t]["median_fix"])
check(f"{t} median, submitted drift", np.median(sub[:, -1]), res["single"][t]["median_submitted"])
print(f"submitted / corrected median = {np.median(sub[:, -1]) / np.median(fix[:, -1]):.5f}; "
      f"exp(-30 s^2 / 2) = {np.exp(-HW['horizon'] * s ** 2 / 2):.5f}")
tab("single").iloc[:, :5]"""),

("md", """With the same draws every submitted path is the corrected path times `exp(-30 s^2 / 2)`, and the check prints
exactly that ratio. The error is small for the calm stocks, {{results.single.AAPL.drift_gap_30d:.1%}} of the price for
AAPL and {{results.single.JPM.drift_gap_30d:.1%}} for JPM over 30 days, and largest for the volatile ones: {{results.single.NVDA.drift_gap_30d:.1%}} for NVDA and
{{results.single.TSLA.drift_gap_30d:.1%}} for TSLA. It moves the whole distribution, so it shifts the band as well as
the median.

Every corrected median sits above today's price because the drift comes from three strong years. That drift is the
least reliable input. The standard error of a mean of `n` daily returns is `s / sqrt(n)`; for AAPL the mean is
{{results.stats.AAPL.mean:.3%}} a day with a standard error of {{results.stats.AAPL.drift_se:.3%}}. The table below
shows each drift with its standard error."""),

("code", """n = len(lr)
pd.DataFrame({t: {"daily mean": res["stats"][t]["mean"], "std error": res["stats"][t]["sd"] / np.sqrt(n),
                  "t-stat": res["stats"][t]["mean"] / (res["stats"][t]["sd"] / np.sqrt(n))} for t in STOCKS}).T.round(5)"""),

("md", """At the 5% level only {{results.prose.drift_sig}} have a drift distinguishable from zero (t-statistics
{{results.stats.NVDA.drift_t:.1f}} and {{results.stats.JPM.drift_t:.1f}}). For the other stocks the 30-day median carries
a guess at the trend that three years of data cannot pin down. Over 30 days the spread swamps the drift anyway, as the next plot shows."""),

("md", """## 7. Question 5: history and simulated paths

The plot shows the last {{results.figure_settings.history_days}} trading days of 2025,
{{results.figure_settings.paths_shown}} of the simulated paths, the 5% to 95% band of all
{{config.homework.paths}}, and, in orange, the price that actually followed. The homework could not draw the orange line;
I can because the rebuild ran after the window ended."""),

("code", """fig("paths")"""),

("md", """The bands widen with the square root of time, wider for TSLA and NVDA than for JPM. {{results.prose.n_inside}} of
the 5 actual prices end inside their bands. MSFT does not: it falls through January and drops sharply at the end of
the month, ending at
{{results.single.MSFT.realised:.2f}}, below the band's lower edge of {{results.single.MSFT.band_lo:.2f}}."""),

("md", """## 8. Extension 1: scoring the homework's own forecast

The homework's simulation is a forecast, so it can be scored. For each stock I take the price on the 30th trading day
after the window, {{results.single.AAPL.realised_date}}, and ask two things: is it inside the 90% band, and at which
percentile of the simulated prices did it land? A calibrated model puts the actual price at a random percentile."""),

("code", """tab("single")[["Ticker", "Median in 30 days", "90% band", "Actual", "Inside"]].assign(
    **{"Percentile": [f"{res['single'][t]['realised_pct_rank']:.0%}" for t in STOCKS]})"""),

("md", """{{results.prose.n_inside}} of 5 inside, as claim c5 required. But all {{results.prose.n_below_median}} landed below
their median, at an average percentile of {{results.prose.mean_pct_rank:.0%}}. That looks bad and proves little. The
five stocks are correlated and share one month, so this is closer to one draw than five. Over the same 30 days the
S&P 500 moved {{results.prose.market_30d:+.1%}}, while the medians assumed the strong drift of 2023 to 2025. One month
cannot judge a model, so the next check uses {{results.rolling.n_origins}} forecast dates."""),

("md", """## 9. Extension 2: rolling forecasts, normal against bootstrap

Every {{config.extension.rolling.every}} trading days from {{config.extension.rolling.first_origin}} to
{{config.extension.rolling.last_origin}} I stand at that day, estimate the mean and standard deviation from the trailing
{{config.extension.rolling.window}} days, and simulate {{config.extension.rolling.paths}} paths 30 days ahead with two
models:

* normal: the homework's model with the corrected drift;
* bootstrap: 30 daily returns drawn with replacement from the same trailing 252, which keeps their fat tails.

For each forecast I record the percentile of the simulated 30-day prices at which the actual price landed. If a model is
right, its 90% band holds the price 90% of the time and the percentiles are spread evenly. That makes
{{results.rolling.n_origins}} forecast dates and {{results.rolling.n:,}} forecasts. The check recomputes the coverage
from the saved forecasts."""),

("code", """roll = pd.read_csv(ROOT / "reports" / "rolling_forecasts.csv")
lo, hi = HW["band"]
check("normal band coverage", roll.pit_normal.between(lo, hi).mean(), res["rolling"]["cover_normal"])
check("bootstrap band coverage", roll.pit_boot.between(lo, hi).mean(), res["rolling"]["cover_boot"])
display(tab("rolling"))
fig("pit")"""),

("md", """The normal band held the price {{results.rolling.cover_normal:.1%}} of the time and the bootstrap band
{{results.rolling.cover_boot:.1%}}. Misses split evenly: {{results.rolling.below_normal:.0%}} below the band and
{{results.rolling.above_normal:.0%}} above. Both histograms of percentiles are roughly flat. By stock the normal band
held AAPL {{results.rolling.by_ticker.AAPL.in_normal:.0%}} of the time, MSFT {{results.rolling.by_ticker.MSFT.in_normal:.0%}},
NVDA {{results.rolling.by_ticker.NVDA.in_normal:.0%}}, JPM {{results.rolling.by_ticker.JPM.in_normal:.0%}} and TSLA
{{results.rolling.by_ticker.TSLA.in_normal:.0%}}.

How precise is 89%? The 30-day windows overlap, so a new forecast every {{config.extension.rolling.every}} days shares
most of its outcome with the one before. Only about {{results.rolling.n_eff_per_ticker:.0f}} forecasts per stock are
independent, roughly {{results.rolling.n_eff_total:.0f}} in total, and even that treats the five correlated stocks as
separate. The standard error of a coverage rate near 90% is then at least {{results.rolling.se_cover:.1%}}, and the
normal band's coverage is {{results.rolling.z_normal:.1f}} standard errors from 90%. Claim c3 holds to the letter,
since {{results.rolling.cover_normal:.1%}} is below 90%, but the gap is noise.

Why does a normal model that is badly wrong for one day work for 30? A 30-day log return is the sum of 30 daily ones.
If the days were independent, the excess kurtosis of the sum would be the daily one divided by 30, so even
{{results.prose.max_kurt_ticker}}'s would
fall from {{results.stats.AAPL.excess_kurtosis:.1f}} to {{results.prose.iid_30d_excess_kurt_max:.2f}}: the central
limit theorem at work. Volatility clustering slows
this down, but over these years not by enough to break the band. The bootstrap keeps the daily tails and throws away
the clustering, the same as the normal, so by 30 days the two models say nearly the same thing. That is why claim c4
fails."""),

("md", """## 10. The claims

Written into `config.yaml` and committed before the check ran (`git log config.yaml`)."""),

("code", """tab("claims")"""),

("md", """{{results.prose.n_hold}} of {{results.prose.n_claims}} hold. c1 and c2 were safe bets on daily data. c3 holds by a
margin far inside its noise. c4, the one I expected to show the most, fails: the bootstrap did not beat the normal band.
c5 holds, with MSFT the one miss."""),

("md", """## 11. Re-evaluation

What replicates. The homework's five answers, now with the drift corrected. The statistics and histograms do not
depend on the drift and use the same definitions as the R script, so they should match it on the same data; without R
on this machine I could not run it to confirm.

What does not. The submitted simulation: its drift is too low by `s^2 / 2` a day. The effect over 30 days is small
next to the band, so the plots in the submission would look almost the same, but it is a real error and it grows with
volatility and horizon.

What the check says, in order of size. First, the 30-day band is about right in spite of daily fat tails, because
adding 30 days together pulls the distribution toward normal. Second, the bootstrap is no fix at this horizon, since
the fat tails it keeps wash out the same way. Third, the single month after the window says almost nothing: all five
stocks fell below their median together.

What I got wrong. The drift line in the R script: `mu - sigma^2 / 2` is right when `mu` is a mean of simple
returns, and I fed it a mean of log returns. In the plan, I expected the bootstrap to help (c4) and the normal band to fall clearly short
(c3); neither happened.

Against my proposal. Everything planned was done. Added after the first run, and marked where they appear: the
standard error and effective sample size of the coverage rate, the S&P 500's move over the scored month, the drift
t-statistics, the 30-day kurtosis implied by independent days, and the EDA lecture's Q-Q plots, Shapiro-Wilk test and
Student-t fit, which I had left out of both the submission and the plan.

Limits. Five large stocks picked by me, all with positive returns from 2023 to 2025. The rolling check covers only
2024 and 2025, a short record for rare large moves. Coverage counts the 90% band only; a model can hit 90% and still be
badly shaped inside it."""),

("md", """## References

* Brooks, C. (2019). Introductory Econometrics for Finance, 4th ed. Cambridge University Press. Chapter 2, the course
  reading for moments and distributions.
* Cont, R. (2001). Empirical properties of asset returns: stylized facts and statistical issues. Quantitative Finance
  1(2), 223-236. Fat tails, volatility clustering, and returns over longer horizons looking more normal.
* Diebold, F. X., Gunther, T. A. and Tay, A. S. (1998). Evaluating density forecasts with applications to financial
  risk management. International Economic Review 39(4), 863-883. Scoring a forecast by the percentile the outcome lands
  at.
* Efron, B. (1979). Bootstrap methods: another look at the jackknife. Annals of Statistics 7(1), 1-26.
* Jarque, C. M. and Bera, A. K. (1987). A test for normality of observations and regression residuals. International
  Statistical Review 55(2), 163-172.
* Mandelbrot, B. (1963). The variation of certain speculative prices. Journal of Business 36(4), 394-419.
* Course material (kept local): the statistics basics lecture (chapter 2), the EDA lecture and `code_eda_new.R`, and the
  R basics lecture and `code_funs_loops_cont.R`."""),

("md", """## 12. Wrap up

No, these five stocks' daily log returns are not normal: every one rejects normality, with
{{results.prose.beyond3_ratio_min:.1f}} to {{results.prose.beyond3_ratio_max:.1f}} times the normal rate of extreme
days. Yes, a normal 30-day simulation would have covered what came next about as often
as it promised: {{results.rolling.cover_normal:.1%}} for a 90% band over {{results.rolling.n:,}} rolling forecasts, with
the gap from 90% well within its noise. The homework's own forecast held the actual price for
{{results.prose.n_inside}} of 5 stocks. What the normal model gets wrong is the single day, not the month, and the part
I got wrong was the drift, now fixed."""),
]


def build(ctx: dict) -> nbf.NotebookNode:
    cells = []
    for kind, text in CELLS:
        if kind == "md":
            cells.append(nbf.v4.new_markdown_cell(render_text(text, ctx)))
        else:
            cells.append(nbf.v4.new_code_cell(text))
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


def markdown_of(nb) -> list[str]:
    return [c["source"] for c in nb["cells"] if c["cell_type"] == "markdown"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    nb = build(load_context(ROOT))
    if args.check:
        current = nbf.read(OUT, as_version=4) if OUT.exists() else None
        if current is None or markdown_of(current) != markdown_of(nb):
            print("out of date:", OUT.relative_to(ROOT))
            sys.exit(1)
        print("up to date")
    else:
        OUT.parent.mkdir(exist_ok=True)
        nbf.write(nb, OUT)
        print(OUT.relative_to(ROOT))
