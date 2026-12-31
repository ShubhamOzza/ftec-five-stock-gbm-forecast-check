"""Price paths under normal log returns, and a bootstrap of past log returns."""
from __future__ import annotations

import numpy as np


def normal_paths(s0: float, mu_log: float, sd: float, days: int, paths: int, rng, drift_fix: bool = True) -> np.ndarray:
    """Paths of prices. With drift_fix, mu_log (the mean daily log return) is the log drift. Without it, sigma^2/2 is
    subtracted again, as the submitted R code did."""
    drift = mu_log if drift_fix else mu_log - 0.5 * sd ** 2
    z = rng.standard_normal((paths, days))
    return s0 * np.exp(np.cumsum(drift + sd * z, axis=1))


def bootstrap_paths(s0: float, past_log_returns: np.ndarray, days: int, paths: int, rng) -> np.ndarray:
    draw = rng.choice(past_log_returns, size=(paths, days), replace=True)
    return s0 * np.exp(np.cumsum(draw, axis=1))
