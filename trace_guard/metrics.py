"""Metrics and statistics: Wilson interval, episode-level cluster bootstrap, sign-flip test."""
from __future__ import annotations

import math
import numpy as np


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def cluster_ratio_ci(num, den, B=2000, seed=0):
    """Ratio sum(num)/sum(den) with a cluster bootstrap that resamples EPISODES.
    If the point estimate is exactly 0 or 1 the bootstrap interval degenerates, so a
    Wilson interval with n = number of episodes that contribute to the denominator is
    reported instead (conservative)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    keep = den > 0
    if den.sum() == 0:
        return float("nan"), (float("nan"), float("nan")), "n/a"
    est = num.sum() / den.sum()
    if est in (0.0, 1.0):
        n = int(keep.sum())
        return est, wilson(int(round(est * n)), n), "wilson"
    rng = np.random.default_rng(seed)
    n = len(num)
    idx = rng.integers(0, n, size=(B, n))
    d = den[idx].sum(1)
    r = np.where(d > 0, num[idx].sum(1) / np.where(d > 0, d, 1), np.nan)
    lo, hi = np.nanpercentile(r, [2.5, 97.5])
    return est, (float(lo), float(hi)), "bootstrap"


def signflip_p(diff, n_perm=20000, seed=0):
    """Two-sided sign-flip permutation test on paired per-episode differences."""
    diff = np.asarray(diff, float)
    diff = diff[diff != 0]
    if len(diff) == 0:
        return 1.0
    rng = np.random.default_rng(seed)
    obs = abs(diff.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diff)))
    perm = np.abs((signs * diff).mean(1))
    return float((np.sum(perm >= obs - 1e-12) + 1) / (n_perm + 1))
