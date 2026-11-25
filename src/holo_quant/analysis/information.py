"""Discrete entropies and mutual information with the Miller-Madow bias correction.

The plug-in MI estimate of two independent variables is biased upwards by about
(|X|-1)(|Y|-1) / (2 N ln 2) bits; the Miller-Madow correction removes this leading term, so the
corrected estimate fluctuates around zero (and may be slightly negative) under independence.
"""
from __future__ import annotations

import numpy as np


def entropy(counts, base: float = 2.0, correction: str | None = None) -> float:
    c = np.asarray(counts, dtype=float).ravel()
    total = c.sum()
    if total <= 0:
        return 0.0
    p = c[c > 0] / total
    h = float(-(p * np.log(p)).sum())
    if correction == "miller_madow":
        h += (np.count_nonzero(c) - 1) / (2.0 * total)
    elif correction is not None:
        raise ValueError(f"unknown correction {correction!r}")
    return h / np.log(base)


def contingency(x, y) -> np.ndarray:
    _, xi = np.unique(np.asarray(x), return_inverse=True)
    _, yi = np.unique(np.asarray(y), return_inverse=True)
    table = np.zeros((xi.max() + 1 if xi.size else 0, yi.max() + 1 if yi.size else 0))
    np.add.at(table, (xi.ravel(), yi.ravel()), 1)
    return table


def mutual_information_from_table(table, base: float = 2.0, correction: str | None = "miller_madow") -> float:
    t = np.asarray(table, dtype=float)
    if t.size == 0 or t.sum() == 0:
        return 0.0
    return (
        entropy(t.sum(axis=1), base, correction)
        + entropy(t.sum(axis=0), base, correction)
        - entropy(t, base, correction)
    )


def mutual_information(x, y, base: float = 2.0, correction: str | None = "miller_madow") -> float:
    return mutual_information_from_table(contingency(x, y), base, correction)


def conditional_mutual_information(x, y, z, base: float = 2.0, correction: str | None = "miller_madow") -> float:
    """I(X; Y | Z) = sum_z p(z) I(X; Y | Z = z)."""
    x, y, z = np.asarray(x), np.asarray(y), np.asarray(z)
    n = len(z)
    if n == 0:
        return 0.0
    total = 0.0
    for value in np.unique(z):
        m = z == value
        total += m.sum() / n * mutual_information(x[m], y[m], base, correction)
    return float(total)


def mi_permutation_pvalue(x, y, rng: np.random.Generator, n_perm: int = 200, strata=None) -> float:
    """Permutation p-value of MI(X; Y) (labels x shuffled, optionally within strata)."""
    x = np.asarray(x)
    y = np.asarray(y)
    observed = mutual_information(x, y)
    exceed = 0
    for _ in range(n_perm):
        if strata is None:
            xp = rng.permutation(x)
        else:
            xp = x.copy()
            for value in np.unique(strata):
                idx = np.flatnonzero(np.asarray(strata) == value)
                xp[idx] = rng.permutation(x[idx])
        exceed += mutual_information(xp, y) >= observed
    return (exceed + 1) / (n_perm + 1)
