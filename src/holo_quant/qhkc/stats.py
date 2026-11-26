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


# --------------------------------------------------------------------------- decisions and paired comparisons
QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)


def decision_summary(symbols, labels) -> dict:
    """Binary decisions against the true symbols (1 = positive class): confusion matrix, accuracy,
    bit error rate, false-positive / false-negative rates (Wilson intervals) and Fisher's exact test of
    independence of decision and true symbol."""
    s = np.asarray(symbols).astype(int)
    y = np.asarray(labels).astype(int)
    tp, tn = int(np.sum((s == 1) & (y == 1))), int(np.sum((s == 0) & (y == 0)))
    fp, fn = int(np.sum((s == 1) & (y == 0))), int(np.sum((s == 0) & (y == 1)))
    n = tp + tn + fp + fn
    acc = rate_summary(tp + tn, n, 0.5)
    return {"confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp}, "n": n, "accuracy": acc,
            "bit_error_rate": 1.0 - acc["rate"], "fpr": rate_summary(fp, fp + tn, None),
            "fnr": rate_summary(fn, fn + tp, None),
            "fisher_p_independence": float(_st.fisher_exact([[tn, fp], [fn, tp]])[1])}


def roc_points(scores, labels, fpr_grid=tuple(np.round(np.linspace(0, 1, 21), 2))) -> dict:
    """ROC curve sampled on a fixed FPR grid: the largest TPR reachable with FPR <= grid value."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels).astype(bool)
    thr = np.unique(s)[::-1]
    tpr = np.r_[0.0, [np.mean(s[y] >= t) for t in thr]]
    fpr = np.r_[0.0, [np.mean(s[~y] >= t) for t in thr]]
    return {"fpr": list(fpr_grid), "tpr": [float(tpr[fpr <= g + 1e-12].max()) for g in fpr_grid]}


def separation(scores, labels) -> dict:
    """Class means / SDs of a score, d' = (m1 - m0) / sqrt((v0 + v1) / 2) and score quantiles per class."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels).astype(bool)
    m0, m1, v0, v1 = s[~y].mean(), s[y].mean(), s[~y].var(ddof=1), s[y].var(ddof=1)
    return {"mean": [float(m0), float(m1)], "sd": [float(np.sqrt(v0)), float(np.sqrt(v1))],
            "d_prime": float((m1 - m0) / np.sqrt((v0 + v1) / 2)) if v0 + v1 > 0 else float("nan"),
            "quantiles": {"levels": list(QUANTILES), "class0": np.quantile(s[~y], QUANTILES).tolist(),
                          "class1": np.quantile(s[y], QUANTILES).tolist()}}


def delong(scores_list, labels) -> tuple[np.ndarray, np.ndarray]:
    """AUCs of several scores on the SAME trials and their DeLong covariance matrix (midrank form)."""
    y = np.asarray(labels).astype(bool)
    m, n = int(y.sum()), int((~y).sum())
    k = len(scores_list)
    v10, v01, aucs = np.empty((k, m)), np.empty((k, n)), np.empty(k)
    for r, sc in enumerate(scores_list):
        sc = np.asarray(sc, dtype=float)
        x, z = sc[y], sc[~y]
        txz = _st.rankdata(np.r_[x, z])
        aucs[r] = (txz[:m].sum() - m * (m + 1) / 2) / (m * n)
        v10[r] = (txz[:m] - _st.rankdata(x)) / n
        v01[r] = 1.0 - (txz[m:] - _st.rankdata(z)) / m
    cov = np.atleast_2d(np.cov(v10)) / m + np.atleast_2d(np.cov(v01)) / n
    return aucs, cov


def paired_comparison(scores_a, scores_b, symbols_a, symbols_b, labels, rng: np.random.Generator,
                      n_boot: int = 2000, delta: float = 0.01) -> dict:
    """Decoder A versus decoder B on the same trials.

    AUC difference (A - B): DeLong z test and 95 % interval, paired stratified bootstrap 95 % interval,
    equivalence (TOST: DeLong 90 % interval inside +-delta). Decisions: accuracy difference, exact
    McNemar test on the discordant trials, agreement rate. Score correlation (Pearson)."""
    y = np.asarray(labels).astype(int)
    a, b = np.asarray(scores_a, dtype=float), np.asarray(scores_b, dtype=float)
    if not (a.shape == b.shape == y.shape):
        raise ValueError("paired comparison needs both decoders' scores on the same trials")
    aucs, cov = delong([a, b], y)
    d = float(aucs[0] - aucs[1])
    sd = float(np.sqrt(max(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1], 0.0)))
    z = d / sd if sd > 0 else 0.0
    i1, i0 = np.nonzero(y == 1)[0], np.nonzero(y == 0)[0]
    boot = np.empty(int(n_boot))
    for t in range(int(n_boot)):
        idx = np.r_[rng.choice(i0, i0.size), rng.choice(i1, i1.size)]
        boot[t] = roc_auc(a[idx], y[idx]) - roc_auc(b[idx], y[idx])
    ca, cb = np.asarray(symbols_a) == y, np.asarray(symbols_b) == y
    only_a, only_b = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    mcn = float(_st.binomtest(only_a, only_a + only_b, 0.5).pvalue) if only_a + only_b else 1.0
    return {"auc": [float(aucs[0]), float(aucs[1])], "delta_auc": d, "delta_auc_sd": sd,
            "delta_auc_ci95": [d - 1.96 * sd, d + 1.96 * sd], "delong_p": float(2 * _st.norm.sf(abs(z))),
            "bootstrap_ci95": np.quantile(boot, (0.025, 0.975)).tolist() if boot.size else None, "n_boot": int(n_boot),
            "equivalence_delta": delta, "equivalent": bool(abs(d) + 1.6448536269514722 * sd < delta),
            "accuracy": [float(ca.mean()), float(cb.mean())], "delta_accuracy": float(ca.mean() - cb.mean()),
            "mcnemar": {"only_a_correct": only_a, "only_b_correct": only_b, "p": mcn},
            "agreement": float(np.mean(np.asarray(symbols_a) == np.asarray(symbols_b))),
            "score_correlation": float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan"),
            "n": [int((y == 0).sum()), int((y == 1).sum())]}
