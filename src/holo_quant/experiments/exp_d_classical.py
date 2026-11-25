"""Experiment D — classical control (local hidden variables with predefined correlations).

Sources: the quantum engine, ``InstructionSetLHV`` and ``BlochVectorLHV``; settings: Pauli
(X/Y/Z on both sides) and CHSH. Expected picture:

* with Pauli settings only, LHV models reproduce the Bell-state statistics exactly — such data
  can NOT tell quantum from classical;
* the CHSH settings separate them: quantum S = 2 sqrt2, any LHV model S <= 2.

All sources must be non-signalling. Experiment D therefore also guards the methods against
mistaking ordinary classical correlation for a quantum (or signalling) effect.
"""
from __future__ import annotations

import numpy as np

from ..analysis.correlations import chsh_from_table, correlations_by_label
from ..analysis.validation import CheckResult, ValidationReport, compare_with_theory, statistical_no_signalling
from ..classical.lhv import BlochVectorLHV, InstructionSetLHV
from ..config import NoiseConfig
from ..quantum import theory
from ..quantum.bases import MeasurementBasis
from ..quantum.engine import make_engine
from ..quantum.schedule import AliceCondition, build_schedule
from .base import Experiment, ExperimentResult


class ExperimentD(Experiment):
    name = "D_classical"
    title = "Classical LHV control vs quantum source"

    def _run(self) -> ExperimentResult:
        cfg, qc = self.config, self.qc
        n = qc.n_pairs
        noise = NoiseConfig()
        src = self.source()
        quantum = make_engine(qc.engine, src, noise)
        sources = {
            "quantum": quantum,
            "lhv_instruction_set": InstructionSetLHV(qc.bell_state),
            "lhv_bloch_vector": BlochVectorLHV(qc.bell_state),
        }
        bob_bases = self.bob_bases()
        pauli = tuple(AliceCondition(f"M_{b}", basis=MeasurementBasis.preset(b)) for b in ("X", "Y", "Z"))
        (a0, a1), (b0, b1) = theory.chsh_settings()
        root = self.streams()

        q_pauli = np.array([[theory.correlation(src, noise, c, b) for b in bob_bases] for c in pauli])
        q_chsh = theory.chsh_value(src, noise, (a0, a1), (b0, b1))
        bloch = sources["lhv_bloch_vector"]
        lhv_chsh_table = np.array([[bloch.expected_correlation(a.basis.vector, b.vector) for b in (b0, b1)] for a in (a0, a1)])
        lhv_chsh = float(lhv_chsh_table[0, 0] + lhv_chsh_table[0, 1] + lhv_chsh_table[1, 0] - lhv_chsh_table[1, 1])

        validation = ValidationReport()
        batches, results = {}, {}
        for key, source in sources.items():
            sp = root.child(key).child("pauli")
            bp = source.generate(build_schedule(n, pauli, bob_bases, sp), sp, series_id=f"{self.name}/{key}/pauli")
            batches[f"{key}/pauli"] = bp
            cp = correlations_by_label(bp.bob, bp.truth)
            validation.add(statistical_no_signalling(bp.bob, bp.truth, cfg.alpha, cfg.equivalence_alpha,
                                                     f"no_signalling_statistical[{key}/pauli]"))
            pauli_check = validation.add(compare_with_theory(
                f"pauli_correlations_vs_quantum_theory[{key}]", cp["E"], q_pauli, cp["n"], kind="correlation",
                z_tol=cfg.z_tolerance, labels=[f"{c.name}x{b.name}" for c in pauli for b in bob_bases]))
            entry = {"pauli_measured": cp["E"], "pauli_se": cp["se"], "pauli_matches_quantum": pauli_check.passed}

            if key == "lhv_instruction_set":
                entry["chsh"] = "not applicable: the instruction-set model only defines Pauli-axis answers"
            else:
                sc = root.child(key).child("chsh")
                bc = source.generate(build_schedule(n, (a0, a1), (b0, b1), sc), sc, series_id=f"{self.name}/{key}/chsh")
                batches[f"{key}/chsh"] = bc
                validation.add(statistical_no_signalling(bc.bob, bc.truth, cfg.alpha, cfg.equivalence_alpha,
                                                         f"no_signalling_statistical[{key}/chsh]"))
                cc = correlations_by_label(bc.bob, bc.truth)
                s_val, s_se = chsh_from_table(cc["E"], cc["se"])
                s_th = q_chsh if key == "quantum" else lhv_chsh
                entry.update({"chsh_measured": s_val, "chsh_se": s_se, "chsh_theory": s_th,
                              "chsh_minus_2_in_sigma": (s_val - 2.0) / s_se})
                expected_table = (np.array([[theory.correlation(src, noise, a, b) for b in (b0, b1)] for a in (a0, a1)])
                                  if key == "quantum" else lhv_chsh_table)
                validation.add(compare_with_theory(f"chsh_correlations_vs_model_theory[{key}]", cc["E"], expected_table,
                                                   cc["n"], kind="correlation", z_tol=cfg.z_tolerance))
            results[key] = entry

        q, lhv = results["quantum"], results["lhv_bloch_vector"]
        separation = validation.add(CheckResult(
            name="chsh_separates_quantum_from_lhv",
            passed=bool(q["chsh_minus_2_in_sigma"] > cfg.z_tolerance and lhv["chsh_measured"] <= 2.0 + cfg.z_tolerance * lhv["chsh_se"]),
            kind="statistical",
            summary=(f"quantum S = {q['chsh_measured']:.4f} +- {q['chsh_se']:.4f}; "
                     f"LHV S = {lhv['chsh_measured']:.4f} +- {lhv['chsh_se']:.4f} (classical bound 2)"),
            details={"quantum": q["chsh_measured"], "lhv": lhv["chsh_measured"]},
        ))

        report = {
            **self.header(),
            "engine": quantum.name,
            "n_pairs_per_series": n,
            "quantum_theory": {"pauli": q_pauli, "chsh": q_chsh},
            "lhv_bloch_theory": {"chsh_table": lhv_chsh_table, "chsh": lhv_chsh},
            "sources": results,
            "conclusions": {
                "pauli_settings_distinguish_quantum_from_lhv": not all(
                    results[k]["pauli_matches_quantum"] for k in ("lhv_instruction_set", "lhv_bloch_vector")),
                "chsh_distinguishes_quantum_from_lhv": separation.passed,
            },
            "interpretation": (
                "Measurements along X/Y/Z alone are reproduced exactly by classical shared randomness; "
                "only settings at intermediate angles (CHSH) reveal the quantum correlations."
            ),
        }
        return ExperimentResult(
            name=self.name,
            run_id=self.run_id(),
            config=cfg,
            batches=batches,
            report=report,
            validation=validation,
            extra_arrays={"bell_source": self.bell_source_arrays(noise)},
        )
