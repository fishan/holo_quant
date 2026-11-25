"""Correlation estimators. These need Alice's outcomes, i.e. they are post-experiment analysis."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..data.schemas import NO_CLICK, BobObservation, GroundTruth


@dataclass(frozen=True)
class CorrelatorEstimate:
    value: float
    se: float
    n: int


def correlator(alice_outcome, bob_outcome) -> CorrelatorEstimate:
    """E = <s_A s_B> over coincidences, s = 1 - 2 * outcome; se = sqrt((1 - E^2) / n)."""
    a = np.asarray(alice_outcome)
    b = np.asarray(bob_outcome)
    m = (a >= 0) & (b >= 0)
    n = int(m.sum())
    if n == 0:
        return CorrelatorEstimate(float("nan"), float("nan"), 0)
    s = (1.0 - 2.0 * a[m]) * (1.0 - 2.0 * b[m])
    e = float(s.mean())
    return CorrelatorEstimate(e, float(np.sqrt(max(1.0 - e * e, 0.0) / n)), n)


def correlations_by_label(bob: BobObservation, truth: GroundTruth) -> dict[str, np.ndarray]:
    """E[label, bob_basis] over coincidences (Alice must measure in the labelled condition)."""
    n_labels, n_bases = len(truth.label_names), len(bob.basis_catalog)
    a, b = truth.alice.outcome, bob.outcome
    coinc = (a >= 0) & (b >= 0)
    sums = np.zeros((n_labels, n_bases))
    counts = np.zeros((n_labels, n_bases))
    idx = (truth.label[coinc].astype(np.intp), bob.basis[coinc].astype(np.intp))
    np.add.at(sums, idx, (1.0 - 2.0 * a[coinc]) * (1.0 - 2.0 * b[coinc]))
    np.add.at(counts, idx, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        e = np.where(counts > 0, sums / counts, np.nan)
        se = np.where(counts > 0, np.sqrt(np.clip(1.0 - e**2, 0.0, None) / counts), np.nan)
    return {"E": e, "se": se, "n": counts.astype(np.int64)}


def chsh_from_table(e: np.ndarray, se: np.ndarray, alice_rows=(0, 1), bob_cols=(0, 1)) -> tuple[float, float]:
    """S = E(a0,b0) + E(a0,b1) + E(a1,b0) - E(a1,b1) with its standard error."""
    (a0, a1), (b0, b1) = alice_rows, bob_cols
    s = e[a0, b0] + e[a0, b1] + e[a1, b0] - e[a1, b1]
    s_se = np.sqrt(se[a0, b0] ** 2 + se[a0, b1] ** 2 + se[a1, b0] ** 2 + se[a1, b1] ** 2)
    return float(s), float(s_se)


def bob_counts_by_label(bob: BobObservation, truth: GroundTruth) -> np.ndarray:
    """Counts [label, bob_basis, category] with categories (outcome 0, outcome 1, no click).

    This is the UNCONDITIONAL view: Bob's data grouped only by Alice's hidden choice.
    """
    counts = np.zeros((len(truth.label_names), len(bob.basis_catalog), 3), dtype=np.int64)
    cat = np.where(bob.outcome == NO_CLICK, 2, bob.outcome).astype(np.intp)
    np.add.at(counts, (truth.label.astype(np.intp), bob.basis.astype(np.intp), cat), 1)
    return counts


def conditional_bob_counts(bob: BobObservation, truth: GroundTruth) -> np.ndarray:
    """Counts [label, alice_outcome, bob_basis, bob_outcome] over coincidences (CONDITIONAL view)."""
    a, b = truth.alice.outcome, bob.outcome
    m = (a >= 0) & (b >= 0)
    counts = np.zeros((len(truth.label_names), 2, len(bob.basis_catalog), 2), dtype=np.int64)
    np.add.at(
        counts,
        (truth.label[m].astype(np.intp), a[m].astype(np.intp), bob.basis[m].astype(np.intp), b[m].astype(np.intp)),
        1,
    )
    return counts
