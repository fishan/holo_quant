"""Statistical summaries of QHKC (thin layer over holo_quant.analysis, stages 1-4).

AUC: Mann-Whitney estimate; two-sided asymptotic Mann-Whitney p; 95 % interval from the
Hanley-McNeil SE; equivalence to chance by TOST (90 % interval of AUC - 0.5 with the null SE
inside +-delta). Rates (accuracy, bit error, false alarm, detection): Wilson interval and exact
two-sided binomial test. Holm within named families.
"""
from __future__ import annotations

import numpy as np
from scipy import stats as _st

from ..analysis.evaluation import mann_whitney_pvalue, null_auc_se
from ..analysis.metrics import auc_standard_error, roc_auc
from ..analysis.stats import holm_adjust, tost_equivalent, wilson_interval


def auc_summary(scores, labels, delta: float = 0.1) -> dict:
    y = np.asarray(labels).astype(int)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    auc = roc_auc(scores, y)
    se = auc_standard_error(auc, n1, n0)
    se0 = null_auc_se(n0, n1)
    return {"auc": auc, "ci95": (auc - 1.96 * se, auc + 1.96 * se), "p_two_sided": mann_whitney_pvalue(scores, y),
            "n": [n0, n1], "null_se": se0, "chance_equivalent": bool(tost_equivalent(auc - 0.5, se0, delta)),
            "delta": delta}


def rate_summary(k: int, n: int, p0: float | None = 0.5) -> dict:
    lo, hi = wilson_interval(k, n)
    out = {"k": int(k), "n": int(n), "rate": float(k / n) if n else float("nan"), "ci95": (float(lo), float(hi))}
    if p0 is not None and n:
        out["p_two_sided_vs"] = {"p0": p0, "p": float(_st.binomtest(int(k), int(n), p0).pvalue)}
    return out


def holm(pvalues) -> np.ndarray:
    p = np.asarray(list(pvalues), dtype=float)
    return holm_adjust(p) if p.size else p
