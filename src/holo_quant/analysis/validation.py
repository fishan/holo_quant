"""Physical validation of the simulator and of datasets.

* exact checks work on density matrices (tolerance ~1e-10);
* statistical checks work on samples (chi-square + Holm, TOST equivalence bounds, sigma tests).

A passed statistical no-signalling check means "no evidence of dependence at level alpha";
the size of any possible effect is bounded separately by ``max_equivalence_margin``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Iterable, Sequence

import numpy as np

from ..config import NoiseConfig
from ..data.schemas import NO_CLICK, BobObservation, GroundTruth, PairBatch
from ..quantum import theory
from ..quantum.alice import AliceStation
from ..quantum.bases import MeasurementBasis
from ..quantum.bob import BobStation
from ..quantum.linalg import ATOL, bloch_vector, trace_distance
from ..quantum.schedule import AliceCondition
from ..quantum.sources import BellSource
from .correlations import bob_counts_by_label
from .information import conditional_mutual_information
from .stats import chi2_homogeneity, equivalence_margin, holm_adjust, proportion_difference, wilson_interval


@dataclass
class CheckResult:
    name: str
    passed: bool
    kind: str            # "exact" | "statistical" | "structural"
    summary: str
    details: dict = field(default_factory=dict)


@dataclass
class ValidationReport:
    checks: list[CheckResult] = field(default_factory=list)

    def add(self, check: CheckResult) -> CheckResult:
        self.checks.append(check)
        return check

    def extend(self, checks: Iterable[CheckResult]) -> None:
        self.checks.extend(checks)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    @property
    def failed(self) -> list[CheckResult]:
        return [c for c in self.checks if not c.passed]

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "n_checks": len(self.checks),
            "n_failed": len(self.failed),
            "checks": [asdict(c) for c in self.checks],
        }


# ---------------------------------------------------------------------------- no-signalling
def exact_no_signalling(
    source: BellSource,
    noise: NoiseConfig,
    conditions: Sequence[AliceCondition],
    bob_bases: Sequence[MeasurementBasis],
    atol: float = ATOL,
    name: str = "no_signalling_exact",
) -> CheckResult:
    """rho_B after each of Alice's conditions (unitary, then non-selective measurement) == reference."""
    ref_state = theory.noisy_pair_state(source, noise)
    ref = BobStation.reduced_state(ref_state)
    rows, max_dev = [], 0.0
    for cond in conditions:
        st = AliceStation.apply(ref_state, cond.unitary)
        if cond.basis is not None:
            st = AliceStation.measure_nonselective(st, cond.basis)
        rb = BobStation.reduced_state(st)
        dev = float(np.max(np.abs(rb - ref)))
        max_dev = max(max_dev, dev)
        rows.append(
            {
                "condition": cond.name,
                "max_abs_deviation": dev,
                "bob_bloch": bloch_vector(rb),
                "bob_p0": {b.name: float(BobStation.outcome_probabilities(rb, b)[0]) for b in bob_bases},
            }
        )
    return CheckResult(
        name=name,
        passed=max_dev <= atol,
        kind="exact",
        summary=f"max |rho_B(condition) - rho_B(reference)| = {max_dev:.2e} (atol {atol:.0e})",
        details={"reference_bob_bloch": bloch_vector(ref), "max_abs_deviation": max_dev, "atol": atol, "conditions": rows},
    )


def statistical_no_signalling(
    bob: BobObservation,
    truth: GroundTruth,
    alpha: float = 0.01,
    equivalence_alpha: float = 0.05,
    name: str = "no_signalling_statistical",
) -> CheckResult:
    """Is Bob's UNCONDITIONAL outcome distribution independent of Alice's hidden choice?

    Per Bob basis: chi-square test of (Alice condition) x (outcome 0 / 1 / no click), Holm
    correction across bases. Per cell: P(b=0 | condition, basis) vs the other conditions with a
    TOST equivalence margin, and the conditional mutual information I(label; b | basis).
    """
    counts = bob_counts_by_label(bob, truth)          # [label, basis, category]
    n_labels, n_bases, _ = counts.shape
    raw = np.array([chi2_homogeneity(counts[:, j, :]).p_value for j in range(n_bases)])
    adjusted = holm_adjust(raw)
    cells, margins = [], []
    for j in range(n_bases):
        k_total = counts[:, j, 0].sum()
        n_total = counts[:, j, :2].sum()
        for l in range(n_labels):
            k = int(counts[l, j, 0])
            n_det = int(counts[l, j, :2].sum())
            k_rest, n_rest = k_total - k, n_total - n_det
            if n_det == 0 or n_rest == 0:
                continue
            diff, se = proportion_difference(k, n_det, k_rest, n_rest)
            margin = equivalence_margin(diff, se, equivalence_alpha)
            margins.append(margin)
            lo, hi = wilson_interval(k, n_det)
            cells.append(
                {
                    "condition": truth.label_names[l],
                    "bob_basis": bob.basis_catalog[j],
                    "n_detected": n_det,
                    "n_no_click": int(counts[l, j, 2]),
                    "p0": k / n_det,
                    "p0_ci95": [float(lo), float(hi)],
                    "diff_vs_rest": diff,
                    "equivalence_margin": margin,
                }
            )
    det = bob.outcome != NO_CLICK
    cmi = conditional_mutual_information(truth.label[det], bob.outcome[det], bob.basis[det])
    min_adj = float(adjusted.min()) if adjusted.size else 1.0
    max_margin = float(max(margins)) if margins else float("nan")
    return CheckResult(
        name=name,
        passed=bool(min_adj >= alpha),
        kind="statistical",
        summary=(
            f"min Holm-adjusted p = {min_adj:.3g} (alpha {alpha}); "
            f"|P(b=0|cond) - P(b=0|rest)| < {max_margin:.4f} (TOST {1 - equivalence_alpha:.0%} bound); "
            f"I(cond; b | basis) = {cmi:.2e} bits"
        ),
        details={
            "alpha": alpha,
            "p_values_raw": dict(zip(bob.basis_catalog, raw.tolist())),
            "p_values_holm": dict(zip(bob.basis_catalog, adjusted.tolist())),
            "max_equivalence_margin": max_margin,
            "conditional_mutual_information_bits": cmi,
            "cells": cells,
        },
    )


def stream_invariance(bob_a: BobObservation, bob_b: BobObservation, name: str = "bob_stream_invariance") -> CheckResult:
    """Same seed, different Alice behaviour: are Bob's raw records bit-for-bit identical?"""
    same_bases = bool(np.array_equal(bob_a.basis, bob_b.basis))
    equal = float(np.mean(bob_a.outcome == bob_b.outcome)) if len(bob_a) else 1.0
    return CheckResult(
        name=name,
        passed=same_bases and equal == 1.0,
        kind="structural",
        summary=f"Bob's bases identical: {same_bases}; identical outcomes: {equal:.6%}",
        details={"bases_identical": same_bases, "fraction_identical_outcomes": equal},
    )


# ---------------------------------------------------------------------------- engines
def exact_engine_consistency(batch: PairBatch, atol: float = ATOL, name: str = "engine_consistency_exact") -> CheckResult:
    """P(a) P(b|a) [Lueders collapse]  ==  P(a, b) [joint Born rule]  and  sum_a P(a,b) == P(b) [rho_B]."""
    d = batch.diag
    measured = batch.truth.alice.measured
    if not measured.any():
        return CheckResult(name, True, "exact", "Alice never measures: nothing to compare", {})
    causal = d.p_alice[measured][:, :, None] * d.p_bob_given_alice[measured]
    joint = d.p_joint[measured]
    dev_collapse = float(np.max(np.abs(causal - joint)))
    dev_marginal = float(np.max(np.abs(joint.sum(axis=1) - d.p_bob[measured])))
    dev = max(dev_collapse, dev_marginal)
    return CheckResult(
        name=name,
        passed=dev <= atol,
        kind="exact",
        summary=f"max |P(a)P(b|a) - P(a,b)| = {dev_collapse:.2e}; max |sum_a P(a,b) - P(b)| = {dev_marginal:.2e}",
        details={"collapse_vs_joint": dev_collapse, "joint_vs_bob_marginal": dev_marginal, "atol": atol},
    )


def statistical_engine_agreement(
    batch_1: PairBatch, batch_2: PairBatch, alpha: float = 0.01, name: str = "engine_agreement_statistical"
) -> CheckResult:
    """Two independent series (e.g. LocalEngine vs CausalEngine): same joint law P(a, b) per setting?"""
    rows, raw = [], []
    for l, cond_name in enumerate(batch_1.truth.label_names):
        for j, basis_name in enumerate(batch_1.bob.basis_catalog):
            table = []
            for batch in (batch_1, batch_2):
                a, b = batch.truth.alice.outcome, batch.bob.outcome
                m = (batch.truth.label == l) & (batch.bob.basis == j) & (a >= 0) & (b >= 0)
                table.append(np.bincount(2 * a[m].astype(np.intp) + b[m].astype(np.intp), minlength=4))
            res = chi2_homogeneity(np.array(table))
            raw.append(res.p_value)
            rows.append({"condition": cond_name, "bob_basis": basis_name, "p_value": res.p_value, "counts": table})
    adjusted = holm_adjust(raw)
    for row, p in zip(rows, adjusted):
        row["p_holm"] = float(p)
    min_adj = float(adjusted.min()) if adjusted.size else 1.0
    return CheckResult(
        name=name,
        passed=bool(min_adj >= alpha),
        kind="statistical",
        summary=f"{batch_1.source} vs {batch_2.source}: min Holm-adjusted p = {min_adj:.3g} over {len(rows)} settings",
        details={"alpha": alpha, "settings": rows},
    )


# ---------------------------------------------------------------------------- steering
def exact_steering(
    source: BellSource,
    noise: NoiseConfig,
    alice_bases: Sequence[MeasurementBasis],
    atol: float = ATOL,
    name: str = "steering_exact",
) -> CheckResult:
    """Different conditional ensembles of Bob's states, identical average (= Bob's local state)."""
    ref = theory.reference_bob_state(source, noise)
    rows, max_dev = [], 0.0
    for basis in alice_bases:
        ens = theory.steering_ensemble(source, noise, basis)
        dev = float(np.max(np.abs(ens["average"] - ref)))
        max_dev = max(max_dev, dev)
        rows.append(
            {
                "alice_basis": basis.name,
                "p_a": ens["p_a"],
                "bob_bloch_given_a": [bloch_vector(r) for r in ens["rho_b_given_a"]],
                "trace_distance_between_conditional_states": float(trace_distance(*ens["rho_b_given_a"])),
                "average_minus_reference": dev,
            }
        )
    return CheckResult(
        name=name,
        passed=max_dev <= atol,
        kind="exact",
        summary=f"every ensemble averages to Bob's local state (max deviation {max_dev:.2e})",
        details={"reference_bob_bloch": bloch_vector(ref), "ensembles": rows},
    )


# ---------------------------------------------------------------------------- theory comparisons
def compare_with_theory(
    name: str,
    observed,
    expected,
    n,
    *,
    kind: str,
    z_tol: float = 5.0,
    labels: Sequence[str] | None = None,
) -> CheckResult:
    """|observed - expected| <= z_tol * se_theory for every entry (se from the THEORETICAL value).

    kind = "frequency": se = sqrt(p (1-p) / n);  kind = "correlation": se = sqrt((1 - E^2) / n).
    Entries whose theoretical se is 0 (deterministic outcomes) must match to 1e-9.
    """
    obs = np.asarray(observed, dtype=float).ravel()
    exp = np.asarray(expected, dtype=float).ravel()
    cnt = np.asarray(n, dtype=float).ravel()
    if kind == "frequency":
        var = exp * (1.0 - exp)
    elif kind == "correlation":
        var = 1.0 - exp**2
    else:
        raise ValueError(f"unknown kind {kind!r}")
    valid = (cnt > 0) & np.isfinite(obs)
    with np.errstate(divide="ignore", invalid="ignore"):
        se = np.sqrt(np.clip(var, 0.0, None) / cnt)
        z = np.where(se > 0, (obs - exp) / se, 0.0)
    ok = np.abs(obs - exp) <= z_tol * np.nan_to_num(se) + 1e-9
    passed = bool(np.all(ok[valid]))
    abs_z = np.abs(z[valid]) if valid.any() else np.array([0.0])
    entries = []
    for i in np.flatnonzero(valid):
        entries.append(
            {
                "label": labels[i] if labels is not None else int(i),
                "observed": obs[i],
                "expected": exp[i],
                "n": int(cnt[i]),
                "z": float(z[i]),
                "ok": bool(ok[i]),
            }
        )
    return CheckResult(
        name=name,
        passed=passed,
        kind="statistical",
        summary=f"{int(valid.sum())} entries vs exact theory: max |z| = {float(abs_z.max()):.2f} (tolerance {z_tol} sigma)",
        details={"z_tolerance": z_tol, "max_abs_z": float(abs_z.max()), "entries": entries},
    )
