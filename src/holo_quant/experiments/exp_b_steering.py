"""Experiment B — quantum steering: conditional vs unconditional data.

Alice measures her qubit in Z, X or Y (her random choice); Bob measures in X, Y or Z.

* unconditional data — Bob's records alone (``bob_observations.npz``): their distribution must
  not depend on Alice's basis choice;
* conditional data  — Bob's records joined with Alice's outcomes (``conditional_dataset.npz``):
  this requires Alice's classical data and shows the steered ensembles.

The primary series uses the configured engine; a cross-check series uses the other engine
(independent randomness) and must follow the same joint law.
"""
from __future__ import annotations

import numpy as np

from ..analysis.correlations import bob_counts_by_label, conditional_bob_counts, correlations_by_label
from ..analysis.validation import (
    ValidationReport,
    compare_with_theory,
    exact_engine_consistency,
    exact_no_signalling,
    exact_steering,
    statistical_engine_agreement,
    statistical_no_signalling,
)
from ..data.schemas import PairBatch
from ..quantum import theory
from ..quantum.bases import MeasurementBasis
from ..quantum.schedule import AliceCondition, build_schedule
from .base import Experiment, ExperimentResult, bob_distribution

ALICE_BASES = ("Z", "X", "Y")


def conditional_dataset(batch: PairBatch) -> dict[str, np.ndarray]:
    """Bob's data joined with Alice's basis and outcome. NOT an input for Bob-side decoders."""
    return {
        "event_index": batch.bob.event_index,
        "bob_basis": batch.bob.basis,
        "bob_outcome": batch.bob.outcome,
        "bob_basis_catalog": np.array(batch.bob.basis_catalog, dtype=np.str_),
        "alice_basis": batch.truth.alice.basis,
        "alice_outcome": batch.truth.alice.outcome,
        "alice_basis_catalog": np.array(batch.truth.alice.basis_catalog, dtype=np.str_),
    }


class ExperimentB(Experiment):
    name = "B_steering"
    title = "Quantum steering: conditional vs unconditional Bob data"

    def conditions(self) -> tuple[AliceCondition, ...]:
        return tuple(AliceCondition(f"M_{b}", basis=MeasurementBasis.preset(b)) for b in ALICE_BASES)

    def _run(self) -> ExperimentResult:
        cfg, qc = self.config, self.qc
        src, noise = self.source(), qc.noise
        conds = self.conditions()
        bob_bases = self.bob_bases()
        root = self.streams()

        primary = self.engine()
        other = self.engine("causal" if qc.engine == "local" else "local")

        s_main = root.child("main")
        sched = build_schedule(qc.n_pairs, conds, bob_bases, s_main, design=cfg.design, block_size=cfg.block_size)
        main = primary.generate(sched, s_main, series_id=f"{self.name}/main")
        s_x = root.child("cross_check")
        sched_x = build_schedule(qc.n_pairs, conds, bob_bases, s_x)
        cross = other.generate(sched_x, s_x, series_id=f"{self.name}/cross_check")

        validation = ValidationReport()
        validation.add(exact_no_signalling(src, noise, conds, bob_bases))
        ns = validation.add(
            statistical_no_signalling(main.bob, main.truth, cfg.alpha, cfg.equivalence_alpha, "no_signalling_statistical[unconditional]")
        )
        st = validation.add(exact_steering(src, noise, [c.basis for c in conds]))
        validation.add(exact_engine_consistency(main, name="engine_consistency_exact[main]"))
        validation.add(exact_engine_consistency(cross, name="engine_consistency_exact[cross_check]"))
        agree = validation.add(statistical_engine_agreement(main, cross, cfg.alpha))

        # conditional frequencies P(b = 0 | Alice basis, Alice outcome, Bob basis)
        cc = conditional_bob_counts(main.bob, main.truth)  # [label, a, bob_basis, b]
        obs, exp, n, labels, rows = [], [], [], [], []
        for l, c in enumerate(conds):
            p0_theory = [theory.conditional_bob_p0(src, noise, c, b) for b in bob_bases]
            for a in (0, 1):
                for j, b in enumerate(bob_bases):
                    tot = int(cc[l, a, j].sum())
                    p_obs = cc[l, a, j, 0] / tot if tot else np.nan
                    obs.append(p_obs)
                    exp.append(p0_theory[j][a])
                    n.append(tot)
                    labels.append(f"A={c.basis.name},a={a},B={b.name}")
                    rows.append({"alice_basis": c.basis.name, "alice_outcome": a, "bob_basis": b.name,
                                 "n": tot, "p0_observed": p_obs, "p0_theory": p0_theory[j][a]})
        cond_check = validation.add(
            compare_with_theory("conditional_frequencies_vs_theory", obs, exp, n, kind="frequency",
                                z_tol=cfg.z_tolerance, labels=labels)
        )
        corr = correlations_by_label(main.bob, main.truth)
        expected = np.array([[theory.correlation(src, noise, c, b) for b in bob_bases] for c in conds])
        corr_check = validation.add(
            compare_with_theory("correlations_vs_theory", corr["E"], expected, corr["n"], kind="correlation",
                                z_tol=cfg.z_tolerance, labels=[f"{c.name} x {b.name}" for c in conds for b in bob_bases])
        )

        unc = bob_counts_by_label(main.bob, main.truth)
        unconditional = []
        for l, c in enumerate(conds):
            for j, b in enumerate(bob_bases):
                det = int(unc[l, j, :2].sum())
                unconditional.append({"alice_basis": c.basis.name, "bob_basis": b.name, "n": det,
                                      "p0": unc[l, j, 0] / det if det else None})

        report = {
            **self.header(),
            "engines": {"primary": primary.name, "cross_check": other.name},
            "n_pairs": qc.n_pairs,
            "bob_distribution": bob_distribution(main.bob),
            "unconditional": {"table": unconditional, "no_signalling": ns.details},
            "conditional": {"table": rows, "max_abs_z": cond_check.details["max_abs_z"]},
            "correlations": {
                "alice_bases": list(ALICE_BASES),
                "bob_bases": [b.name for b in bob_bases],
                "measured": corr["E"],
                "theory": expected,
                "se": corr["se"],
                "max_abs_z": corr_check.details["max_abs_z"],
            },
            "steering_ensembles": st.details,
            "engine_agreement": {"summary": agree.summary},
            "interpretation": (
                "Alice's measurement basis selects WHICH ensemble Bob's qubit belongs to (visible in "
                "the conditional data), but every ensemble averages to the same local state, so the "
                "unconditional data carry no information about her choice."
            ),
        }
        return ExperimentResult(
            name=self.name,
            run_id=self.run_id(),
            config=cfg,
            batches={"main": main, "cross_check": cross},
            report=report,
            validation=validation,
            extra_arrays={"bell_source": self.bell_source_arrays(), "conditional_dataset": conditional_dataset(main)},
        )
