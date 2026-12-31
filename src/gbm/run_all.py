"""The five homework questions and the forecast check; writes reports/results.json and the figures.

    PYTHONPATH=src python -m gbm.run_all
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from . import figures as G, sim
from .config import ROOT, load_config
from .data import prices


def _pairs(c: pd.DataFrame) -> dict:
    """The most and least correlated pair of stocks."""
    pairs = [(a, b, c.loc[a, b]) for i, a in enumerate(c.index) for b in c.index[i + 1:]]
    hi, lo = max(pairs, key=lambda x: x[2]), min(pairs, key=lambda x: x[2])
    return {"corr_max_pair": f"{hi[0]} and {hi[1]}", "corr_max": float(hi[2]),
            "corr_min_pair": f"{lo[0]} and {lo[1]}", "corr_min": float(lo[2])}


def _tfit(x: pd.Series) -> dict:
    df, loc, scale = stats.t.fit(x)
    ll_t = float(stats.t.logpdf(x, df, loc, scale).sum())
    ll_n = float(stats.norm.logpdf(x, x.mean(), x.std(ddof=0)).sum())
    return {"t_df": float(df), "t_loglik_gain": ll_t - ll_n}


def main() -> None:
    cfg = load_config()
    d, hw, ex = cfg["data"], cfg["homework"], cfg["extension"]
    px_all = prices(cfg)
    end = pd.Timestamp(d["end"])
    px = px_all[px_all.index < end].dropna()
    stocks = d["stocks"]
    lr = np.log(px[stocks + [d["market"]]]).diff().dropna()
    res = {"data": {"n_days": len(px), "first": str(px.index[0].date()), "last": str(px.index[-1].date()),
                    "tbill_mean": float(px[d["tbill"]].mean()), "tbill_last": float(px[d["tbill"]].iloc[-1])}}

    # Q1 and Q2: exploration and the four statistics
    q2 = {}
    for t in stocks + [d["market"]]:
        x = lr[t]
        jb = stats.jarque_bera(x)
        q2[t] = {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "skew": float(stats.skew(x)),
                 "kurtosis": float(stats.kurtosis(x, fisher=False)), "excess_kurtosis": float(stats.kurtosis(x)),
                 "ann_return": float(x.mean() * 252), "ann_vol": float(x.std(ddof=1) * np.sqrt(252)),
                 "jb_p": float(jb.pvalue), "worst": float(x.min()), "best": float(x.max()),
                 "share_beyond_3sd": float((np.abs(x - x.mean()) > 3 * x.std()).mean()),
                 "shapiro_p": float(stats.shapiro(x).pvalue),
                 # Student-t fitted by maximum likelihood; the EDA lecture compares t Q-Q plots for a few df by eye
                 **_tfit(x),
                 "drift_se": float(x.std(ddof=1) / np.sqrt(len(x))), "drift_t": float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x))))}
    res["stats"] = q2
    res["corr"] = lr[stocks].corr().round(4).to_dict()
    res["beta"] = {t: float(np.cov(lr[t], lr[d["market"]])[0, 1] / lr[d["market"]].var()) for t in stocks}

    # Q4 and Q5: 30-day paths from the last close, corrected drift and the submitted drift
    after = px_all[px_all.index >= end][stocks].dropna()
    lo, hi = hw["band"]
    single, paths_store = {}, {}
    for t in stocks:
        s0 = float(px[t].iloc[-1])
        # the same random draws for both drifts, so the difference is the drift alone
        k = stocks.index(t)
        p_fix = sim.normal_paths(s0, q2[t]["mean"], q2[t]["sd"], hw["horizon"], hw["paths"], np.random.default_rng(hw["seed"] + k), True)
        p_sub = sim.normal_paths(s0, q2[t]["mean"], q2[t]["sd"], hw["horizon"], hw["paths"], np.random.default_rng(hw["seed"] + k), False)
        real = float(after[t].iloc[hw["horizon"] - 1]) if len(after) >= hw["horizon"] else float("nan")
        band = np.quantile(p_fix[:, -1], [lo, hi])
        single[t] = {"s0": s0, "median_fix": float(np.median(p_fix[:, -1])), "median_submitted": float(np.median(p_sub[:, -1])),
                     "band_lo": float(band[0]), "band_hi": float(band[1]), "realised": real,
                     "realised_date": str(after.index[hw["horizon"] - 1].date()), "inside": bool(band[0] <= real <= band[1]),
                     "realised_pct_rank": float((p_fix[:, -1] <= real).mean()),
                     "drift_gap_30d": float(np.exp(0.5 * q2[t]["sd"] ** 2 * hw["horizon"]) - 1)}
        paths_store[t] = p_fix
    res["single"] = single

    # extension: rolling forecasts
    r = ex["rolling"]
    rng2 = np.random.default_rng(hw["seed"] + 1)
    full = np.log(px_all[stocks].dropna())
    dates = full.index
    origins = dates[(dates >= pd.Timestamp(r["first_origin"])) & (dates <= pd.Timestamp(r["last_origin"]))][::r["every"]]
    rows = []
    for o in origins:
        i = dates.get_loc(o)
        if i - r["window"] < 0 or i + hw["horizon"] >= len(dates):
            continue
        for t in stocks:
            past = full[t].iloc[i - r["window"]: i + 1].diff().dropna().to_numpy()
            s0 = float(np.exp(full[t].iloc[i]))
            real = float(np.exp(full[t].iloc[i + hw["horizon"]]))
            pn = sim.normal_paths(s0, past.mean(), past.std(ddof=1), hw["horizon"], r["paths"], rng2)[:, -1]
            pb = sim.bootstrap_paths(s0, past, hw["horizon"], r["paths"], rng2)[:, -1]
            rows.append({"origin": o, "ticker": t, "real": real,
                         "pit_normal": float((pn <= real).mean()), "pit_boot": float((pb <= real).mean())})
    roll = pd.DataFrame(rows)
    roll["in_normal"] = roll.pit_normal.between(lo, hi)
    roll["in_boot"] = roll.pit_boot.between(lo, hi)
    roll.to_csv(ROOT / "reports" / "rolling_forecasts.csv", index=False)
    by = roll.groupby("ticker")[["in_normal", "in_boot"]].mean()
    res["rolling"] = {"n_origins": int(roll.origin.nunique()), "n": len(roll),
                      "cover_normal": float(roll.in_normal.mean()), "cover_boot": float(roll.in_boot.mean()),
                      "below_normal": float((roll.pit_normal < lo).mean()), "above_normal": float((roll.pit_normal > hi).mean()),
                      "by_ticker": by.to_dict(orient="index"),
                      "n_eff_per_ticker": float(roll.origin.nunique() * r["every"] / hw["horizon"])}
    # the 30-day windows overlap, so only about one forecast in horizon/every is new information; treating the five
    # stocks as independent makes this standard error an optimistic (too small) one
    n_eff = res["rolling"]["n_eff_per_ticker"] * len(stocks)
    target = hi - lo
    res["rolling"]["n_eff_total"] = n_eff
    res["rolling"]["target"] = target
    res["rolling"]["se_cover"] = float(np.sqrt(target * (1 - target) / n_eff))
    res["rolling"]["z_normal"] = float((res["rolling"]["cover_normal"] - target) / res["rolling"]["se_cover"])

    cl = {"c1": all(q2[t]["jb_p"] < 0.01 for t in stocks), "c2": all(q2[t]["excess_kurtosis"] > 1 for t in stocks),
          "c3": res["rolling"]["cover_normal"] < hi - lo,
          "c4": abs(res["rolling"]["cover_boot"] - (hi - lo)) < abs(res["rolling"]["cover_normal"] - (hi - lo)),
          "c5": sum(single[t]["inside"] for t in stocks) >= 4}
    res["claims"] = {k: {"text": cfg["claims"][k]["text"], "blind": cfg["claims"][k]["blind"], "holds": bool(v)} for k, v in cl.items()}
    p = lambda x, n=2: f"{x:.{n}%}"
    res["tables"] = {
        "stats": {"columns": ["Ticker", "Mean", "Std dev", "Skewness", "Kurtosis", "Annual vol", "Jarque-Bera p", "Days beyond 3 sd"],
                  "rows": [{"Ticker": t, "Mean": p(v["mean"], 3), "Std dev": p(v["sd"]), "Skewness": f"{v['skew']:.2f}",
                            "Kurtosis": f"{v['kurtosis']:.2f}", "Annual vol": p(v["ann_vol"], 1), "Jarque-Bera p": f"{v['jb_p']:.1e}",
                            "Days beyond 3 sd": p(v["share_beyond_3sd"], 1)} for t, v in q2.items()]},
        "single": {"columns": ["Ticker", "Last close 2025", "Median in 30 days", "Median, submitted drift", "90% band", "Actual", "Inside"],
                   "rows": [{"Ticker": t, "Last close 2025": f"{v['s0']:.2f}", "Median in 30 days": f"{v['median_fix']:.2f}",
                             "Median, submitted drift": f"{v['median_submitted']:.2f}", "90% band": f"{v['band_lo']:.2f} to {v['band_hi']:.2f}",
                             "Actual": f"{v['realised']:.2f}", "Inside": "yes" if v["inside"] else "no"} for t, v in single.items()]},
        "rolling": {"columns": ["Ticker", "Normal band coverage", "Bootstrap band coverage"],
                    "rows": [{"Ticker": t, "Normal band coverage": p(v["in_normal"], 1), "Bootstrap band coverage": p(v["in_boot"], 1)} for t, v in by.iterrows()]
                    + [{"Ticker": "All", "Normal band coverage": p(res["rolling"]["cover_normal"], 1), "Bootstrap band coverage": p(res["rolling"]["cover_boot"], 1)}]},
        "claims": {"columns": ["Claim", "Statement", "Blind", "Result"], "rows": [
            {"Claim": k, "Statement": v["text"], "Blind": "yes" if v["blind"] else "no", "Result": "holds" if v["holds"] else "fails"} for k, v in res["claims"].items()]},
    }
    res["prose"] = {"n_claims": len(cl), "n_hold": int(sum(cl.values())), "n_inside": int(sum(single[t]["inside"] for t in stocks)),
                    "mean_pct_rank": float(np.mean([single[t]["realised_pct_rank"] for t in stocks])),
                    "n_below_median": int(sum(single[t]["realised_pct_rank"] < 0.5 for t in stocks)),
                    **_pairs(lr[stocks].corr()),
                    "normal_3sd": float(2 * stats.norm.sf(3)),
                    "beyond3_min": min(q2[t]["share_beyond_3sd"] for t in stocks),
                    "beyond3_max": max(q2[t]["share_beyond_3sd"] for t in stocks),
                    "beyond3_max_ticker": max(stocks, key=lambda t: q2[t]["share_beyond_3sd"]),
                    "market_30d": float(px_all[d["market"]].dropna().loc[after.index[hw["horizon"] - 1]] / px[d["market"]].iloc[-1] - 1),
                    # if daily returns were independent, the excess kurtosis of a 30-day sum would be the daily one / 30
                    "iid_30d_excess_kurt_max": max(q2[t]["excess_kurtosis"] for t in stocks) / hw["horizon"],
                    "beyond3_ratio_min": min(q2[t]["share_beyond_3sd"] for t in stocks) / float(2 * stats.norm.sf(3)),
                    "beyond3_ratio_max": max(q2[t]["share_beyond_3sd"] for t in stocks) / float(2 * stats.norm.sf(3)),
                    "drift_sig": " and ".join(t for t in stocks if abs(q2[t]["drift_t"]) > stats.norm.ppf(0.975)),
                    "n_drift_sig": int(sum(abs(q2[t]["drift_t"]) > stats.norm.ppf(0.975) for t in stocks)),
                    "t_df_min": min(q2[t]["t_df"] for t in stocks), "t_df_max": max(q2[t]["t_df"] for t in stocks),
                    "n_shapiro_reject": int(sum(q2[t]["shapiro_p"] < 0.01 for t in stocks)),
                    "max_kurt_ticker": max(stocks, key=lambda t: q2[t]["kurtosis"]),
                    "min_kurt_ticker": min(stocks, key=lambda t: q2[t]["kurtosis"])}
    res["figure_settings"] = {"history_days": G.HISTORY_DAYS, "paths_shown": hw["paths"] // G.PATH_STEP}
    res["figures"] = G.make_all(px, lr, q2, paths_store, after, hw, stocks, roll)
    (ROOT / "reports" / "results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8", newline="\n")
    print(json.dumps({k: v["holds"] for k, v in res["claims"].items()}))


if __name__ == "__main__":
    main()
