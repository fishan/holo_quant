"""Frequentist tools: Wilson intervals, chi-square homogeneity, Holm correction, TOST bounds."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy import stats as _st


def z_quantile(p: float) -> float:
    return float(_st.norm.ppf(p))


def wilson_interval(k, n, confidence: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    z = z_quantile(0.5 + confidence / 2.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = k / n
        denom = 1.0 + z**2 / n
        centre = (p + z**2 / (2.0 * n)) / denom
        half = z * np.sqrt(p * (1.0 - p) / n + z**2 / (4.0 * n**2)) / denom
    lo = np.where(n > 0, centre - half, 0.0)
    hi = np.where(n > 0, centre + half, 1.0)
    return lo, hi


@dataclass(frozen=True)
class ChiSquareResult:
    statistic: float
    dof: int
    p_value: float
    n: int


def chi2_homogeneity(table) -> ChiSquareResult:
    """Pearson chi-square test of independence of rows and columns (no continuity correction).

    All-zero rows/columns are dropped; with fewer than two non-empty rows or columns there is
    nothing to compare and the result is (0, dof 0, p = 1).
    """
    t = np.asarray(table, dtype=float)
    t = t[t.sum(axis=1) > 0]
    if t.size:
        t = t[:, t.sum(axis=0) > 0]
    total = int(round(t.sum())) if t.size else 0
    if t.ndim != 2 or t.shape[0] < 2 or t.shape[1] < 2:
        return ChiSquareResult(0.0, 0, 1.0, total)
    expected = np.outer(t.sum(axis=1), t.sum(axis=0)) / t.sum()
    stat = float(((t - expected) ** 2 / expected).sum())
    dof = (t.shape[0] - 1) * (t.shape[1] - 1)
    return ChiSquareResult(stat, dof, float(_st.chi2.sf(stat, dof)), total)


def holm_adjust(p_values) -> np.ndarray:
    """Holm step-down adjusted p-values (controls the family-wise error rate)."""
    p = np.asarray(p_values, dtype=float).ravel()
    m = p.size
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(np.argsort(p, kind="stable")):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        adjusted[idx] = running
    return adjusted


def proportion_difference(k1, n1, k2, n2) -> tuple[float, float]:
    """Difference of two proportions and its unpooled standard error."""
    p1, p2 = k1 / n1, k2 / n2
    se = float(np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2))
    return float(p1 - p2), se


def equivalence_margin(diff: float, se: float, alpha: float = 0.05) -> float:
    """Smallest delta for which the TOST equivalence test (level alpha) would conclude |d| < delta."""
    return float(abs(diff) + z_quantile(1.0 - alpha) * se)


def tost_equivalent(diff: float, se: float, delta: float, alpha: float = 0.05) -> bool:
    return equivalence_margin(diff, se, alpha) < delta


def binomial_z(k, n, p0) -> np.ndarray:
    k, n, p0 = (np.asarray(x, dtype=float) for x in (k, n, p0))
    with np.errstate(divide="ignore", invalid="ignore"):
        return (k / n - p0) / np.sqrt(p0 * (1.0 - p0) / n)


def ks_uniform_pvalue(samples) -> float:
    return float(_st.kstest(np.asarray(samples, dtype=float), "uniform").pvalue)


def bootstrap_ci(
    values: np.ndarray,
    statistic: Callable[[np.ndarray], float],
    rng: np.random.Generator,
    n_boot: int = 2000,
    confidence: float = 0.95,
) -> tuple[float, float]:
    values = np.asarray(values)
    n = len(values)
    stats = np.array([statistic(values[rng.integers(0, n, n)]) for _ in range(n_boot)])
    lo, hi = np.quantile(stats, [(1 - confidence) / 2, (1 + confidence) / 2])
    return float(lo), float(hi)
