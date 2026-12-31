"""Simulation properties, results consistency and document sync."""
import json
import subprocess
import sys

import numpy as np
import pytest

from gbm import sim
from gbm.config import ROOT, load_config

CFG = load_config()
RES = json.loads((ROOT / "reports" / "results.json").read_text(encoding="utf-8"))


def test_corrected_drift_gives_median_s0_exp_mn():
    # with log drift m the median of S_n is S_0 exp(m n)
    p = sim.normal_paths(100.0, 0.001, 0.02, 30, 200_000, np.random.default_rng(0), True)
    assert np.median(p[:, -1]) == pytest.approx(100 * np.exp(0.03), rel=2e-3)


def test_submitted_drift_is_lower_by_exactly_exp_minus_n_s2_over_2():
    a = sim.normal_paths(100.0, 0.001, 0.03, 30, 50, np.random.default_rng(5), True)
    b = sim.normal_paths(100.0, 0.001, 0.03, 30, 50, np.random.default_rng(5), False)
    assert np.allclose(b / a, np.exp(-0.5 * 0.03 ** 2 * np.arange(1, 31)))


def test_bootstrap_only_reuses_past_returns():
    past = np.array([-0.01, 0.0, 0.02])
    p = sim.bootstrap_paths(1.0, past, 1, 1000, np.random.default_rng(1))
    assert set(np.round(np.log(p[:, 0]), 10)) <= set(np.round(past, 10))


def test_claims_match_the_numbers():
    c, r = RES["claims"], RES["rolling"]
    target = CFG["homework"]["band"][1] - CFG["homework"]["band"][0]
    assert c["c1"]["holds"] == all(RES["stats"][t]["jb_p"] < 0.01 for t in CFG["data"]["stocks"])
    assert c["c3"]["holds"] == (r["cover_normal"] < target)
    assert c["c4"]["holds"] == (abs(r["cover_boot"] - target) < abs(r["cover_normal"] - target))
    assert c["c5"]["holds"] == (sum(RES["single"][t]["inside"] for t in CFG["data"]["stocks"]) >= 4)
    assert set(c) == set(CFG["claims"])


def test_rolling_file_matches_results():
    import pandas as pd
    roll = pd.read_csv(ROOT / "reports" / "rolling_forecasts.csv")
    lo, hi = CFG["homework"]["band"]
    assert len(roll) == RES["rolling"]["n"]
    assert roll.pit_normal.between(lo, hi).mean() == pytest.approx(RES["rolling"]["cover_normal"])
    # every forecast is scored on a price after its own date
    assert (pd.to_datetime(roll.origin) <= pd.Timestamp(CFG["extension"]["rolling"]["last_origin"])).all()


@pytest.mark.parametrize("cmd", [["tools/render.py", "--check"], ["tools/make_notebook.py", "--check"]])
def test_documents_are_in_sync(cmd):
    out = subprocess.run([sys.executable, *cmd], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
