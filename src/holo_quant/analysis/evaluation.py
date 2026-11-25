"""Evaluation of decoder scores against the hidden labels (run only AFTER scoring).

For every score vector: ROC-AUC with Hanley-McNeil standard error, an exact two-sided
permutation p-value of |AUC - 0.5| (test labels permuted, trained decoder fixed — valid because
the decoder was fitted on an independent training set), the analytic Mann-Whitney p-value as a
cross-check, accuracy at the decoder's natural threshold 0, sensitivity index d', mutual
information between decision and label (Miller-Madow, bits per window and per pair) and a TOST
equivalence bound for |AUC - 0.5|.

``train_permutation_null`` is the control for the WHOLE pipeline: training labels are permuted
and the decoder refitted. (A single shuffle is not a valid null control under a strong signal;
only the distribution over many permutations is.)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable, Sequence

import numpy as np
from scipy import stats as _st

from .information import mutual_information
from .metrics import auc_standard_error, roc_auc, sensitivity_index
from .stats import equivalence_margin, holm_adjust, wilson_interval, z_quantile


def null_auc_se(n0: int, n1: int) -> float:
    """Standard deviation of the AUC of an uninformative score (no ties)."""
    return float(np.sqrt((n0 + n1 + 1) / (12.0 * n0 * n1)))


def permutation_auc_null(scores, labels, rng: np.random.Generator, n_perm: int, chunk: int = 1000) -> np.ndarray:
    """AUC of the fixed scores under n_perm random permutations of the labels (vectorised)."""
    y = np.asarray(labels).astype(bool)
    ranks = _st.rankdata(np.asarray(scores, dtype=float))
    n1, n0 = int(y.sum()), int((~y).sum())
    out = np.empty(n_perm)
    done = 0
    while done < n_perm:
        m = min(chunk, n_perm - done)
        perm = rng.permuted(np.tile(y, (m, 1)), axis=1)
        out[done:done + m] = (perm @ ranks - n1 * (n1 + 1) / 2.0) / (n1 * n0)
        done += m
    return out


def two_sided_pvalue(observed_auc: float, null_aucs: np.ndarray) -> float:
    exceed = np.count_nonzero(np.abs(null_aucs - 0.5) >= abs(observed_auc - 0.5) - 1e-12)
    return float((exceed + 1) / (null_aucs.size + 1))


def mann_whitney_pvalue(scores, labels) -> float:
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels).astype(bool)
    return float(_st.mannwhitneyu(s[y], s[~y], alternative="two-sided", method="asymptotic").pvalue)


@dataclass
class DecoderEvaluation:
    decoder: str
    n0: int
    n1: int
    auc: float
    auc_se: float
    auc_ci95: tuple[float, float]
    auc_null_se: float
    p_perm: float
    p_mannwhitney: float
    accuracy: float
    accuracy_ci95: tuple[float, float]
    d_prime: float
    mi_decision_bits: float
    mi_decision_bits_per_pair: float
    equivalence_delta: float
    equivalence_margin: float
    equivalent_to_chance: bool
    mean_score: tuple[float, float]

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_scores(name: str, scores, labels, rng: np.random.Generator, *, n_perm: int, window_size: int,
                    equivalence_delta: float, equivalence_alpha: float = 0.05) -> DecoderEvaluation:
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels).astype(int)
    if s.shape != y.shape:
        raise ValueError("one label per score is required")
    n1, n0 = int(y.sum()), int((1 - y).sum())
    auc = roc_auc(s, y)
    se = auc_standard_error(auc, n1, n0)
    z = z_quantile(0.975)
    null = permutation_auc_null(s, y, rng, n_perm)
    pred = (s > 0).astype(int)
    correct = int((pred == y).sum())
    lo, hi = wilson_interval(correct, len(y))
    mi = mutual_information(pred, y) if np.unique(pred).size > 1 else 0.0
    margin = equivalence_margin(auc - 0.5, se, equivalence_alpha)
    return DecoderEvaluation(
        decoder=name,
        n0=n0,
        n1=n1,
        auc=auc,
        auc_se=se,
        auc_ci95=(auc - z * se, auc + z * se),
        auc_null_se=null_auc_se(n0, n1),
        p_perm=two_sided_pvalue(auc, null),
        p_mannwhitney=mann_whitney_pvalue(s, y),
        accuracy=correct / len(y),
        accuracy_ci95=(float(lo), float(hi)),
        d_prime=sensitivity_index(s, y),
        mi_decision_bits=float(mi),
        mi_decision_bits_per_pair=float(mi) / window_size,
        equivalence_delta=float(equivalence_delta),
        equivalence_margin=margin,
        equivalent_to_chance=bool(margin < equivalence_delta),
        mean_score=(float(s[y == 0].mean()), float(s[y == 1].mean())),
    )


def evaluate_all(scores: dict[str, np.ndarray], labels, rng: np.random.Generator, **kwargs) -> dict[str, DecoderEvaluation]:
    return {name: evaluate_scores(name, values, labels, rng, **kwargs) for name, values in scores.items()}


def holm_table(entries: Sequence[tuple[str, float]], alpha: float) -> list[dict]:
    """Holm-adjusted p-values of (test name, raw p) pairs and the rejection decision."""
    if not entries:
        return []
    adjusted = holm_adjust([p for _, p in entries])
    return [{"test": name, "p": float(p), "p_holm": float(pa), "rejected": bool(pa < alpha)}
            for (name, p), pa in zip(entries, adjusted)]


def train_permutation_null(make_decoder: Callable[[], object], score_name: str, train, train_labels, test, test_labels,
                           rng: np.random.Generator, n_perm: int) -> dict:
    """AUC distribution when the TRAINING labels are permuted and the decoder is refitted."""
    y_train = np.asarray(train_labels).astype(int)
    aucs = []
    for _ in range(int(n_perm)):
        dec = make_decoder().fit(train, rng.permutation(y_train))
        aucs.append(roc_auc(dec.score(test)[score_name], test_labels))
    aucs = np.array(aucs)
    return {"score": score_name, "n_permutations": int(n_perm), "aucs": aucs,
            "mean": float(aucs.mean()), "sd": float(aucs.std(ddof=1)) if aucs.size > 1 else 0.0}
