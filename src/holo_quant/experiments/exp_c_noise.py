"""Experiment C — noise and robustness.

For every noise type on Bob's side and every level p of the grid, two series are generated:
``pauli`` (Alice and Bob measure in X/Y/Z) and ``chsh`` (optimal CHSH settings). Measured
correlations, Bob's marginals and the CHSH value S are compared with exact theory, and
no-signalling is re-tested under noise.

Mapping of p to each noise type: depolarizing / dephasing / amplitude damping use p directly;
``phase_noise`` uses sigma with exp(-sigma^2 / 2) = 1 - p (same coherence loss as dephasing p,
but realised as a random rotation per pair); detector_flip and loss use p as a probability.
"""
from __future__ import annotations

import numpy as np

from ..analysis.correlations import chsh_from_table, correlations_by_label
from ..analysis.stats import holm_adjust
from ..analysis.validation import (
    CheckResult,
    ValidationReport,
    compare_with_theory,
    exact_no_signalling,
    statistical_no_signalling,
)
from ..config import NoiseConfig, SideNoise
from ..quantum import theory
from ..quantum.bases import MeasurementBasis
from ..quantum.channels import dephasing_to_phase_sigma
from ..quantum.engine import make_engine
from ..quantum.schedule import AliceCondition, build_schedule
from .base import Experiment, ExperimentResult

CHSH_CLASSICAL_BOUND = 2.0


def bob_noise(kind: str, p: float) -> NoiseConfig:
    if kind == "phase_noise":
        return NoiseConfig(bob=SideNoise(phase_sigma=dephasing_to_phase_sigma(p)))
    field_name = {"depolarizing": "depolarizing", "dephasing": "dephasing", "amplitude_damping": "amplitude_damping",
                  "detector_flip": "detector_flip", "loss": "loss"}[kind]
    return NoiseConfig(bob=SideNoise(**{field_name: p}))


class ExperimentC(Experiment):
    name = "C_noise"
    title = "Noise and robustness of correlations, CHSH and no-signalling"

    def pauli_conditions(self) -> tuple[AliceCondition, ...]:
        return tuple(AliceCondition(f"M_{b}", basis=MeasurementBasis.preset(b)) for b in ("X", "Y", "Z"))

    def _run(self) -> ExperimentResult:
        cfg, qc = self.config, self.qc
        src = self.source()
        root = self.streams()
        n = cfg.pairs_per_noise_point
        pauli = self.pauli_conditions()
        bob_bases = self.bob_bases()
        (a0, a1), (b0, b1) = theory.chsh_settings()

        batches, rows = {}, []
        ns_raw, ns_names = [], []
        corr_obs, corr_exp, corr_n, corr_lab = [], [], [], []
        marg_obs, marg_exp, marg_n, marg_lab = [], [], [], []
        s_obs, s_exp, s_se_th, s_lab = [], [], [], []
        exact_dev = 0.0

        for kind in cfg.noise_types:
            for p in cfg.noise_grid:
                noise = bob_noise(kind, p)
                engine = make_engine(qc.engine, src, noise)
                tag = f"{kind}_p{p:g}"
                sp = root.child(tag).child("pauli")
                bp = engine.generate(build_schedule(n, pauli, bob_bases, sp), sp, series_id=f"{self.name}/{tag}/pauli")
                sc = root.child(tag).child("chsh")
                bc = engine.generate(build_schedule(n, (a0, a1), (b0, b1), sc), sc, series_id=f"{self.name}/{tag}/chsh")
                batches[f"{tag}/pauli"] = bp
                batches[f"{tag}/chsh"] = bc

                ex = exact_no_signalling(src, noise, pauli + (a0, a1), bob_bases)
                exact_dev = max(exact_dev, ex.details["max_abs_deviation"])
                ns = statistical_no_signalling(bp.bob, bp.truth, cfg.alpha, cfg.equivalence_alpha)
                for basis, pv in ns.details["p_values_raw"].items():
                    ns_raw.append(pv)
                    ns_names.append(f"{tag}:{basis}")

                corr = correlations_by_label(bp.bob, bp.truth)
                expected = np.array([[theory.correlation(src, noise, c, b) for b in bob_bases] for c in pauli])
                corr_obs += corr["E"].ravel().tolist()
                corr_exp += expected.ravel().tolist()
                corr_n += corr["n"].ravel().tolist()
                corr_lab += [f"{tag}:{c.name}x{b.name}" for c in pauli for b in bob_bases]

                counts = bp.bob.counts()
                for j, b in enumerate(bob_bases):
                    # P(b = 0) among all events (no-click included) vs theory
                    expected_obs = theory.bob_observed_probabilities(src, noise, AliceCondition("I"), b)
                    marg_obs.append(counts[j, 0] / counts[j].sum())
                    marg_exp.append(expected_obs[0])
                    marg_n.append(int(counts[j].sum()))
                    marg_lab.append(f"{tag}:P(b=0|{b.name})")

                cc = correlations_by_label(bc.bob, bc.truth)
                s_val, s_se = chsh_from_table(cc["E"], cc["se"])
                s_th = theory.chsh_value(src, noise, (a0, a1), (b0, b1))
                e_th = np.array([[theory.correlation(src, noise, a, b) for b in (b0, b1)] for a in (a0, a1)])
                s_obs.append(s_val)
                s_exp.append(s_th)
                # se of S from the THEORETICAL correlators and the actual coincidence counts
                s_se_th.append(float(np.sqrt(np.sum((1.0 - e_th**2) / cc["n"]))))
                s_lab.append(tag)
                rows.append({
                    "noise_type": kind,
                    "p": p,
                    "bob_noise": noise.bob,
                    "correlations_measured": np.diag(corr["E"]),
                    "correlations_theory": np.diag(expected),
                    "bob_p0_theory": {b.name: float(theory.bob_born_probabilities(src, noise, AliceCondition("I"), b)[0]) for b in bob_bases},
                    "chsh_measured": s_val,
                    "chsh_se": s_se,
                    "chsh_theory": s_th,
                    "chsh_violation_sigma": (s_val - CHSH_CLASSICAL_BOUND) / s_se if s_se > 0 else None,
                    "bell_violation_theory": bool(s_th > CHSH_CLASSICAL_BOUND),
                    "no_signalling_min_p": min(ns.details["p_values_raw"].values()),
                    "no_signalling_equivalence_margin": ns.details["max_equivalence_margin"],
                })

        validation = ValidationReport()
        validation.add(CheckResult(
            name="no_signalling_exact[all noise points]",
            passed=exact_dev <= 1e-10,
            kind="exact",
            summary=f"max |rho_B(condition) - rho_B(reference)| over all points = {exact_dev:.2e}",
            details={"max_abs_deviation": exact_dev},
        ))
        adj = holm_adjust(ns_raw)
        validation.add(CheckResult(
            name="no_signalling_statistical[all noise points]",
            passed=bool(adj.min() >= cfg.alpha),
            kind="statistical",
            summary=f"min Holm-adjusted p = {adj.min():.3g} over {len(adj)} (noise point, basis) tests",
            details={"alpha": cfg.alpha, "tests": [{"test": t, "p": float(pr), "p_holm": float(pa)} for t, pr, pa in zip(ns_names, ns_raw, adj)]},
        ))
        validation.add(compare_with_theory("correlations_vs_theory[all noise points]", corr_obs, corr_exp, corr_n,
                                           kind="correlation", z_tol=cfg.z_tolerance, labels=corr_lab))
        validation.add(compare_with_theory("bob_marginals_vs_theory[all noise points]", marg_obs, marg_exp, marg_n,
                                           kind="frequency", z_tol=cfg.z_tolerance, labels=marg_lab))
        s_dev = np.abs(np.array(s_obs) - np.array(s_exp))
        s_se_arr = np.array(s_se_th)
        s_ok = s_dev <= cfg.z_tolerance * s_se_arr + 1e-9
        validation.add(CheckResult(
            name="chsh_vs_theory[all noise points]",
            passed=bool(s_ok.all()),
            kind="statistical",
            summary=f"max |S - S_theory| / se = {float((s_dev / s_se_arr).max()):.2f} (tolerance {cfg.z_tolerance} sigma)",
            details={"entries": [{"label": l, "S": o, "S_theory": e, "ok": bool(k)} for l, o, e, k in zip(s_lab, s_obs, s_exp, s_ok)]},
        ))

        report = {
            **self.header(),
            "engine": qc.engine,
            "pairs_per_noise_point": n,
            "noise_grid": cfg.noise_grid,
            "noise_types": cfg.noise_types,
            "chsh_threshold_depolarizing_bob": 1.0 - 1.0 / np.sqrt(2.0),
            "points": rows,
            "interpretation": (
                "Noise on Bob's side reduces correlations and the CHSH value (Bell violation disappears "
                "for depolarizing p > 1 - 1/sqrt2 = 0.293); amplitude damping even changes Bob's local "
                "state, yet in every case Bob's statistics remain independent of Alice's choice."
            ),
        }
        return ExperimentResult(
            name=self.name,
            run_id=self.run_id(),
            config=cfg,
            batches=batches,
            report=report,
            validation=validation,
            extra_arrays={"bell_source": self.bell_source_arrays()},
        )
