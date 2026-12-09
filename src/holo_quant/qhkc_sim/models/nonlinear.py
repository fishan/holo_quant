"""Weinberg-type nonlinear quantum mechanics on one party's qubit (Weinberg 1989; Gisin 1990;
Polchinski 1991). The ONLY model here in which signalling can arise from the dynamics itself.

Nonlinear Hamiltonian on qubit S (a homogeneous, energy-like Weinberg form):

    H_NL[rho_S] = epsilon <n.sigma>_{rho_S} n.sigma .

It rotates S about n with angular velocity 2 epsilon <n.sigma>; the rotation preserves <n.sigma>,
so for a qubit without other dynamics the angle after time t is exactly 2 epsilon <n.sigma> t.

What "rho_S" is must be postulated -- this is where the physics differs:

* rule = "branchwise" (Gisin 1990): the nonlinearity acts on the state of S in EACH branch of the
  outcome tree, i.e. on each member of the ensemble that the other party's measurement prepares.
  Alice's choice of basis changes the ensemble {p_k, rho_B|k}; a linear evolution would map every
  such decomposition of rho_B to the same average, a nonlinear one does not -> Bob's unconditioned
  state depends on Alice's choice. Example (phi_plus, n = z, Alice measures along
  (sin th, 0, cos th) at t = 0): <sigma_y>_B(t) = sin th sin(2 epsilon cos th t) (sign set by
  the rotation sense); zero for th = 0 and th = pi/2, non-zero at 45 degrees.
* rule = "reduced" (in the spirit of Polchinski 1991): the nonlinearity acts on the reduced state
  of S averaged over every branch (what S's own density matrix is, whatever happened elsewhere).
  Then Alice's choice does not reach Bob.

Everything else is standard QM (GKSL between events, instruments at events). The executor is the
standard outcome tree with Lie–Trotter splitting: linear propagation for h <= max_step, then the
nonlinear rotation for h.

Audit (2026-12) -- what carries the signal of the "branchwise" rule and how it is classified:
* In ``_rotate`` the rotation of Bob's qubit in each branch is computed from that branch's
  conditional state; the branches are created by ALICE's instrument (``branches``, event loop).
  So Alice's choice of basis enters Bob's evolution through the branch decomposition -- a
  postulated remote state reduction (Alice's measurement instantaneously sets the state that
  Bob's local nonlinear law reads). This is an explicit nonlocal mechanism of the model, declared
  in ``channels`` (category 3, ``categories.EXPLICIT_CHANNEL``), not a property of entanglement.
* The result depends on how the ensemble is split into branches: Alice's measurement (two branches)
  and the same measurement without a record (one branch, the identical non-selective channel, the
  identical rho_AB) give different Bob statistics. Linear QM gives the same for both. Checked in
  the audit study and in tests.
* The signal is the property of THIS nonlinear law combined with THIS branch rule; it is not a
  universal consequence of nonlinear quantum mechanics (the "reduced" rule of the same law gives
  none).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.linalg import expm

from ..categories import EXPLICIT_CHANNEL, Channel
from ..evolution import Branch, Scenario, _finalize, _timeline
from ..operators import pauli_vector
from ..state import DensityMatrix
from .base import PhysicalModel

RULES = ("branchwise", "reduced")


class NonlinearQM(PhysicalModel):
    linear = False
    references = ("Weinberg, Ann. Phys. 194, 336 (1989)", "Gisin, Phys. Lett. A 143, 1 (1990)",
                  "Polchinski, PRL 66, 397 (1991)",
                  "Bollinger et al., PRL 63, 1031 (1989) (bound on such terms: < ~4e-27 of the level energy)")

    def __init__(self, epsilon: float, system: str = "B", axis="z", rule: str = "branchwise") -> None:
        if rule not in RULES:
            raise ValueError(f"rule must be one of {RULES}")
        self.epsilon, self.system, self.rule = float(epsilon), system, rule
        self.n = pauli_vector(axis)
        self.name = f"nonlinear_weinberg({rule}, eps={epsilon:g})"
        self.premises = (
            f"nonlinear Hamiltonian on {system}: H_NL = eps <n.sigma> n.sigma, eps = {epsilon:g}, n = {axis}",
            ("the nonlinearity acts on the conditional state of every branch of the outcome tree "
             "(ensemble members prepared by other parties' measurements are physically real; Gisin 1990)")
            if rule == "branchwise" else
            ("the nonlinearity acts on the reduced state of the system averaged over all branches "
             "(Polchinski-type)"),
            "otherwise standard quantum mechanics",
        )
        self.channels = (
            (Channel("remote_state_reduction", "A->B (any party -> the nonlinear system)",
                     "Bob's nonlinear rotation in each branch is computed from the branch-conditional state "
                     "created by the other party's instrument: the other party's basis choice enters Bob's "
                     "evolution through the branch decomposition (postulated instantaneous state reduction)",
                     "qhkc_sim.models.nonlinear:NonlinearQM._rotate (branchwise loop) + NonlinearQM.branches "
                     "(event loop)", EXPLICIT_CHANNEL),)
            if rule == "branchwise" else ())

    def _rotate(self, vecs: list[np.ndarray], space, h: float) -> list[np.ndarray]:
        d = space.dim

        def unitary(m: float) -> np.ndarray:
            return expm(-1j * self.epsilon * m * h * self.n)

        if self.rule == "reduced":
            avg = DensityMatrix(sum(v for v in vecs).reshape(d, d), space, validate=False)
            m = avg.ptrace(self.system).expectation(self.n) / max(avg.trace(), 1e-300)
            u = unitary(m)
            return [DensityMatrix(v.reshape(d, d), space, validate=False).apply_unitary(u, self.system).matrix.reshape(-1)
                    for v in vecs]
        out = []
        for v in vecs:
            rho = DensityMatrix(v.reshape(d, d), space, validate=False)
            p = rho.trace()
            m = rho.ptrace(self.system).expectation(self.n) / p if p > 0 else 0.0
            out.append(rho.apply_unitary(unitary(m), self.system).matrix.reshape(-1))
        return out

    def branches(self, scenario: Scenario, times: Sequence[float], *, max_step: float = 1e-2,
                 prune: float = 1e-14) -> list[list[Branch]]:
        times = [float(t) for t in times]
        events = [e for e in scenario.events() if e.time <= times[-1]]
        if events and events[0].time < times[0]:
            raise ValueError("an event precedes the first requested time")
        lind, space = scenario.lindbladian(), scenario.space
        d = space.dim
        want = set(times)
        branches = [((), scenario.initial.matrix.reshape(-1))]
        t_now = times[0]
        snaps = {}
        for t in _timeline(times, events):
            while t > t_now + 1e-15:
                h = min(max_step, t - t_now)
                p = lind.propagator(t_now, t_now + h, max_step)
                vecs = self._rotate([p @ v for _, v in branches], space, h)
                branches = [(o, v) for (o, _), v in zip(branches, vecs)]
                t_now += h
            t_now = t
            for e in (e for e in events if e.time == t):
                inst = e.instrument()
                new = []
                for o, v in branches:
                    rho = DensityMatrix(v.reshape(d, d), space, validate=False)
                    for k in range(inst.n_outcomes):
                        w = inst.branch_state(rho, k, e.on)
                        if w.trace() > prune:
                            lab = (e.time, e.party, e.label or inst.name, k) if inst.n_outcomes > 1 else None
                            new.append((o + ((lab,) if lab else ()), w.matrix.reshape(-1)))
                branches = new
            if t in want:
                snaps[t] = _finalize(branches, space)
        return [snaps[t] for t in times]
