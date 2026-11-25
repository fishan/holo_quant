"""Experiment A — Alice's local operations and the no-signalling check.

Alice applies one of I, X, Y, Z, H, RX(t), RY(t), RZ(t) to her qubit; Bob measures in a basis
he chooses at random. Three series:

* ``main``      — Bob's data with the configured design (per pair or message blocks);
* ``invariance``— same seed, but Alice always applies I: with a correct, leak-free simulator
                  Bob's raw records must be bit-for-bit identical to ``main``;
* ``readout``   — Alice additionally measures in X / Y / Z after her operation, showing that her
                  operation IS visible in the joint correlations (only with her data), while
                  Bob's marginals stay unchanged.
"""
from __future__ import annotations

import numpy as np

from ..analysis.correlations import correlations_by_label
from ..analysis.validation import (
    ValidationReport,
    compare_with_theory,
    exact_no_signalling,
    statistical_no_signalling,
    stream_invariance,
)
from ..quantum import theory
from ..quantum.bases import MeasurementBasis
from ..quantum.gates import UnitarySpec
from ..quantum.schedule import AliceCondition, build_schedule
from .base import Experiment, ExperimentResult, bob_distribution


class ExperimentA(Experiment):
    name = "A_local_ops"
    title = "Alice's local operations vs Bob's local statistics (no-signalling)"

    def conditions(self) -> tuple[AliceCondition, ...]:
        out = []
        for op in self.qc.alice_operations:
            theta = self.qc.rotation_theta if op.upper().startswith("R") else 0.0
            spec = UnitarySpec(op, theta)
            out.append(AliceCondition(name=spec.label, unitary=spec))
        return tuple(out)

    def readout_conditions(self) -> tuple[AliceCondition, ...]:
        return tuple(
            AliceCondition(name=f"{c.name}|M_{b}", unitary=c.unitary, basis=MeasurementBasis.preset(b))
            for c in self.conditions()
            for b in ("X", "Y", "Z")
        )

    def _run(self) -> ExperimentResult:
        cfg, qc = self.config, self.qc
        engine = self.engine()
        root = self.streams()
        bob_bases = self.bob_bases()
        conds = self.conditions()

        s_main = root.child("main")
        sched = build_schedule(qc.n_pairs, conds, bob_bases, s_main, design=cfg.design, block_size=cfg.block_size)
        main = engine.generate(sched, s_main, series_id=f"{self.name}/main")

        identity_sched = sched.with_single_condition(AliceCondition("I"))
        invariance = engine.generate(identity_sched, root.child("main"), series_id=f"{self.name}/invariance")

        r_conds = self.readout_conditions()
        s_read = root.child("readout")
        r_sched = build_schedule(qc.n_pairs, r_conds, bob_bases, s_read, design="per_pair")
        readout = engine.generate(r_sched, s_read, series_id=f"{self.name}/readout")

        validation = ValidationReport()
        src, noise = self.source(), qc.noise
        ex = validation.add(exact_no_signalling(src, noise, conds + r_conds, bob_bases))
        ns_main = validation.add(
            statistical_no_signalling(main.bob, main.truth, cfg.alpha, cfg.equivalence_alpha, "no_signalling_statistical[main]")
        )
        ns_read = validation.add(
            statistical_no_signalling(readout.bob, readout.truth, cfg.alpha, cfg.equivalence_alpha, "no_signalling_statistical[readout]")
        )
        inv = validation.add(stream_invariance(main.bob, invariance.bob))

        corr = correlations_by_label(readout.bob, readout.truth)
        expected = np.array([[theory.correlation(src, noise, c, b) for b in bob_bases] for c in r_conds])
        labels = [f"{c.name} x {b.name}" for c in r_conds for b in bob_bases]
        corr_check = validation.add(
            compare_with_theory("readout_correlations_vs_theory", corr["E"], expected, corr["n"],
                                kind="correlation", z_tol=cfg.z_tolerance, labels=labels)
        )

        tensors = {}
        for i, c in enumerate(conds):
            rows = slice(3 * i, 3 * i + 3)
            tensors[c.name] = {
                "alice_bases": ["X", "Y", "Z"],
                "bob_bases": [b.name for b in bob_bases],
                "measured": corr["E"][rows],
                "theory": expected[rows],
                "se": corr["se"][rows],
            }

        report = {
            **self.header(),
            "engine": engine.name,
            "design": cfg.design,
            "n_pairs": qc.n_pairs,
            "alice_conditions": [c.name for c in conds],
            "bob_distribution": bob_distribution(main.bob),
            "no_signalling_exact": ex.details,
            "no_signalling_main": ns_main.details,
            "no_signalling_readout": ns_read.details,
            "bob_stream_invariance": inv.details,
            "readout_correlation_tensors": tensors,
            "readout_vs_theory_max_abs_z": corr_check.details["max_abs_z"],
            "interpretation": (
                "Alice's operation changes the joint correlations (visible only together with her "
                "outcomes) but leaves Bob's local statistics unchanged."
            ),
        }
        return ExperimentResult(
            name=self.name,
            run_id=self.run_id(),
            config=cfg,
            batches={"main": main, "invariance": invariance, "readout": readout},
            report=report,
            validation=validation,
            extra_arrays={"bell_source": self.bell_source_arrays()},
        )
