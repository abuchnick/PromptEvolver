"""Statistical helpers used by Stage 06 — kept self-contained."""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm, wilcoxon


def bootstrap_ci_mean(
    x: np.ndarray | list[float],
    n_resamples: int = 1000,
    ci: float = 0.95,
    rng: int | np.random.Generator | None = None,
) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean of x."""
    x = np.asarray(x, dtype=float)
    if isinstance(rng, int) or rng is None:
        rng = np.random.default_rng(rng)
    n = len(x)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = x[idx].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(means, [alpha, 1.0 - alpha])
    return float(lo), float(hi)


def paired_wilcoxon(
    a: np.ndarray | list[float], b: np.ndarray | list[float]
) -> tuple[float, float, float]:
    """Paired Wilcoxon signed-rank test of (a - b).

    Returns (statistic, two-sided p-value, rank-biserial effect size).
    Effect size in [-1, 1]; positive means a > b on average.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    res = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    diff = a - b
    n_nonzero = int(np.sum(diff != 0))
    if n_nonzero == 0:
        return float(res.statistic), float(res.pvalue), 0.0
    w_plus = float(np.sum(diff > 0)) - 0.5 * float(np.sum(diff == 0))
    w_minus = n_nonzero - w_plus
    total = w_plus + w_minus
    effect = (w_plus - w_minus) / total if total else 0.0
    return float(res.statistic), float(res.pvalue), float(effect)


def wilson_ci(wins: int, n: int, ci: float = 0.95) -> tuple[float, float]:
    """Wilson score CI for a binomial proportion. Edge cases at 0 / n preserved."""
    if n == 0:
        return 0.0, 0.0
    z = norm.ppf(1.0 - (1.0 - ci) / 2.0)
    p = wins / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    halfwidth = (z / denom) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    lo = max(0.0, centre - halfwidth)
    hi = min(1.0, centre + halfwidth)
    if wins == 0:
        lo = 0.0
    if wins == n:
        hi = 1.0
    return float(lo), float(hi)
