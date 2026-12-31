"""Figures for the five-stock homework, written to figures/ and docs/figures/."""
from __future__ import annotations

import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from . import vizstyle as V  # noqa: E402
from .config import ROOT  # noqa: E402


def _save(fig, name):
    p = ROOT / "figures" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p)
    plt.close(fig)
    (ROOT / "docs" / "figures").mkdir(parents=True, exist_ok=True)
    shutil.copy(p, ROOT / "docs" / "figures" / name)
    return f"figures/{name}"


def returns(lr, stocks):
    fig, ax = plt.subplots(len(stocks), 1, figsize=(9, 8), sharex=True)
    for a, t in zip(ax, stocks):
        a.plot(lr.index, lr[t] * 100, color=V.SERIES[0], lw=0.6)
        a.set_ylabel(t, rotation=0, labelpad=18)
    ax[0].set_title("Q1: daily log returns, % (2023 to 2025)")
    fig.tight_layout()
    return _save(fig, "fig1_log_returns.png")


def hists(lr, q2, stocks):
    fig, ax = plt.subplots(1, len(stocks), figsize=(13, 3.2))
    for a, t in zip(ax, stocks):
        x = lr[t] * 100
        a.hist(x, bins=70, density=True, color=V.BLUE_RAMP[2])
        g = np.linspace(x.min(), x.max(), 300)
        a.plot(g, stats.norm.pdf(g, x.mean(), x.std()), color=V.SERIES[1], lw=1.6)
        a.set_title(f"{t}: kurtosis {q2[t]['kurtosis']:.1f}")
        a.set_xlabel("daily log return, %")
        a.set_yticks([])
    fig.suptitle("Q3: histograms with the fitted normal (orange)", y=1.04)
    return _save(fig, "fig2_histograms.png")


HISTORY_DAYS = 120   # days of history drawn before the simulated paths
PATH_STEP = 10       # draw one simulated path in this many


def paths(px, paths_store, after, hw, stocks):
    fig, ax = plt.subplots(len(stocks), 1, figsize=(9, 11))
    for a, t in zip(ax, stocks):
        hist = px[t].iloc[-HISTORY_DAYS:]
        a.plot(hist.index, hist, color=V.INK, lw=1.1)
        fd = after.index[: hw["horizon"]]
        p = paths_store[t][:, : len(fd)]
        for k in range(0, p.shape[0], PATH_STEP):
            a.plot(fd, p[k], color=V.SERIES[0], lw=0.4, alpha=0.35)
        lo, hi = np.quantile(p, hw["band"], axis=0)
        a.fill_between(fd, lo, hi, color=V.SERIES[0], alpha=0.15)
        a.plot(after.index[: hw["horizon"]], after[t].iloc[: hw["horizon"]], color=V.SERIES[1], lw=1.6, label="what happened")
        a.set_ylabel(t, rotation=0, labelpad=18)
    ax[0].set_title(f"Q5: last {HISTORY_DAYS} days, simulated 30-day paths (blue band = 90%) and the actual price (orange)")
    ax[0].legend(loc="upper left")
    fig.tight_layout()
    return _save(fig, "fig3_paths_and_outcome.png")


def pit(roll):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for a, col, name, c in ((ax[0], "pit_normal", "normal", V.SERIES[0]), (ax[1], "pit_boot", "bootstrap", V.SERIES[1])):
        a.hist(roll[col], bins=20, range=(0, 1), color=c)
        a.axhline(len(roll) / 20, color=V.INK_2, ls="--", lw=1, label="perfectly calibrated")
        a.set_title(f"Where the actual price landed, {name} model")
        a.set_xlabel("percentile of the simulated 30-day price")
        a.legend(loc="upper center")
    ax[0].set_ylabel("forecasts")
    return _save(fig, "fig4_calibration.png")


def qq(lr, q2, stocks):
    """Normal Q-Q plots (top) and Student-t Q-Q plots with the fitted degrees of freedom (bottom), as in the EDA lecture."""
    fig, ax = plt.subplots(2, len(stocks), figsize=(13, 5.6))
    n = len(lr)
    grid = np.arange(1, n + 1) / (n + 1)
    for j, t in enumerate(stocks):
        x = np.sort(((lr[t] - lr[t].mean()) / lr[t].std()).to_numpy())
        df = q2[t]["t_df"]
        for i, (theo, name) in enumerate(((stats.norm.ppf(grid), "normal"),
                                          (stats.t.ppf(grid, df) / np.sqrt(df / (df - 2)), f"t, df {df:.1f}"))):
            a = ax[i, j]
            a.scatter(theo, x, s=8, color=V.SERIES[i], linewidths=0)
            lim = max(abs(theo).max(), abs(x).max())
            a.plot([-lim, lim], [-lim, lim], color=V.INK_2, lw=0.9, ls="--")
            a.set_title(f"{t} against {name}", fontsize=9)
            if j == 0:
                a.set_ylabel("sample, sd units")
            if i == 1:
                a.set_xlabel("theoretical, sd units")
    fig.suptitle("Q3: Q-Q plots; points on the dashed line mean the distribution fits", y=1.01)
    fig.tight_layout()
    return _save(fig, "fig5_qq.png")


def make_all(px, lr, q2, paths_store, after, hw, stocks, roll):
    V.apply()
    return {"returns": returns(lr, stocks), "hists": hists(lr, q2, stocks), "qq": qq(lr, q2, stocks),
            "paths": paths(px, paths_store, after, hw, stocks), "pit": pit(roll)}
