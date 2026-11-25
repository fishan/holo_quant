"""Decoder metrics: ROC-AUC (with standard error), accuracy, sensitivity index, permutation test.

Convention: ``scores`` are oriented so that larger values indicate class 1. For a CubePair use
score = -DeltaR (DeltaR > 0 favours class 0).
"""
from __future__ import annotations

import numpy as np
from scipy import stats as _st


def _labels(labels) -> np.ndarray:
    y = np.asarray(labels).astype(int)
    if not np.isin(y, (0, 1)).all():
        raise ValueError("labels must be 0 / 1")
    return y


def roc_auc(scores, labels) -> float:
    """Mann-Whitney estimate of P(score_1 > score_0) (ties count 1/2)."""
    s = np.asarray(scores, dtype=float)
    y = _labels(labels)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0:
        raise ValueError("both classes are required")
    ranks = _st.rankdata(s)
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def auc_standard_error(auc: float, n_pos: int, n_neg: int) -> float:
    """Hanley & McNeil (1982)."""
    q1 = auc / (2.0 - auc)
    q2 = 2.0 * auc**2 / (1.0 + auc)
    var = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc**2) + (n_neg - 1) * (q2 - auc**2)) / (n_pos * n_neg)
    return float(np.sqrt(max(var, 0.0)))


def accuracy(predictions, labels) -> float:
    return float(np.mean(np.asarray(predictions).astype(int) == _labels(labels)))


def sensitivity_index(scores, labels) -> float:
    """d' = (mean_1 - mean_0) / sqrt((var_0 + var_1) / 2)."""
    s = np.asarray(scores, dtype=float)
    y = _labels(labels)
    a, b = s[y == 0], s[y == 1]
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2.0)
    return float((b.mean() - a.mean()) / pooled) if pooled > 0 else 0.0


def permutation_auc_pvalue(scores, labels, rng: np.random.Generator, n_perm: int = 1000) -> float:
    """Two-sided permutation p-value of |AUC - 0.5|."""
    y = _labels(labels)
    observed = abs(roc_auc(scores, y) - 0.5)
    exceed = sum(abs(roc_auc(scores, rng.permutation(y)) - 0.5) >= observed for _ in range(n_perm))
    return (exceed + 1) / (n_perm + 1)
