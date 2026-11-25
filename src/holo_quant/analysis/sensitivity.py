"""Sensitivity: what effect sizes a decoder can detect, and how that scales with data.

Equal-variance Gaussian model of a score: AUC = Phi(d' / sqrt2). For small effects d' grows
linearly with the effect size e (leak eps, persistence q, ...): d' = k e. ``fit_slope`` estimates
k from measured AUCs; ``min_detectable_effect`` turns k into the smallest effect that a test on
N windows per class detects with the given power at level alpha (two-sided), using the null
standard error of the AUC.

Optimal (sufficient-statistic) slopes for the controls of this project, window of W events:

* marginal leak P(b=0) = 0.5 +- eps, statistic = number of zeros:     d' = 4 eps sqrt(W)
* correlation leak P(y_t = y_t-1) = 0.5 +- q/2, statistic = number of agreements:
                                                                     d' = 2 q sqrt(W - 1)
* conditional steering (Alice measures Z, outcome a; Bob depolarizing p), statistic = zeros minus
  ones among Bob's Z-basis events (n_Z ~ W / 3; this difference, unlike the count of zeros alone,
  is insensitive to the random n_Z):     d' = sqrt(n_Z) (1 - p) / sqrt((p/2)(1 - p/2))
"""
from __future__ import annotations

import numpy as np
from scipy import stats as _st

from .evaluation import null_auc_se


def auc_from_dprime(d) -> np.ndarray:
    return _st.norm.cdf(np.asarray(d, dtype=float) / np.sqrt(2.0))


def dprime_from_auc(auc) -> np.ndarray:
    a = np.clip(np.asarray(auc, dtype=float), 1e-12, 1 - 1e-12)
    return np.sqrt(2.0) * _st.norm.ppf(a)


def dprime_se_from_auc(auc, auc_se) -> np.ndarray:
    """Delta-method standard error of d' = sqrt2 Phi^-1(AUC)."""
    a = np.clip(np.asarray(auc, dtype=float), 1e-6, 1 - 1e-6)
    return np.sqrt(2.0) * np.asarray(auc_se, dtype=float) / _st.norm.pdf(_st.norm.ppf(a))


def marginal_leak_dprime(eps, window_size: int) -> np.ndarray:
    return 4.0 * np.asarray(eps, dtype=float) * np.sqrt(window_size)


def correlation_leak_dprime(q, window_size: int) -> np.ndarray:
    return 2.0 * np.asarray(q, dtype=float) * np.sqrt(window_size - 1)


def conditional_dprime(p_depolarizing, window_size: int, n_bases: int = 3) -> np.ndarray:
    p = np.asarray(p_depolarizing, dtype=float)
    n_z = window_size / n_bases
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.sqrt(n_z) * (1.0 - p) / np.sqrt((p / 2.0) * (1.0 - p / 2.0))
    return np.where(p <= 0, np.inf, d)


def fit_slope(effects, aucs, auc_ses, max_auc: float = 0.95) -> dict:
    """Weighted least squares d' = k e through the origin (points with AUC <= max_auc only:
    beyond that the AUC saturates and carries little information about d')."""
    e = np.asarray(effects, dtype=float)
    a = np.asarray(aucs, dtype=float)
    se = np.asarray(auc_ses, dtype=float)
    use = (a <= max_auc) & (e > 0)
    if not use.any():
        return {"k": None, "k_se": None, "n_points": 0}
    d = dprime_from_auc(a[use])
    var = np.maximum(dprime_se_from_auc(a[use], se[use]), 1e-9) ** 2
    w = 1.0 / var
    k = float(np.sum(w * e[use] * d) / np.sum(w * e[use] ** 2))
    k_se = float(1.0 / np.sqrt(np.sum(w * e[use] ** 2)))
    return {"k": k, "k_se": k_se, "n_points": int(use.sum())}


def min_detectable_effect(k: float | None, n_per_class, alpha: float = 0.01, power: float = 0.8) -> np.ndarray:
    """Smallest effect e with P(reject at two-sided level alpha) >= power, N windows per class."""
    n = np.asarray(n_per_class, dtype=float)
    if k is None or not np.isfinite(k) or k <= 0:
        return np.full(n.shape, np.inf)
    z = _st.norm.ppf(1 - alpha / 2) + _st.norm.ppf(power)
    se0 = np.vectorize(lambda m: null_auc_se(int(m), int(m)))(n)
    target = 0.5 + z * se0
    d = np.where(target < 1, dprime_from_auc(np.minimum(target, 1 - 1e-12)), np.inf)
    return d / k
