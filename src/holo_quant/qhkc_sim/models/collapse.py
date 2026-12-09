"""Spontaneous-collapse model (GRW / CSL, effective form for discrete pointer states).

GRW (Ghirardi, Rimini & Weber 1986) and CSL (Pearle 1989; Ghirardi, Pearle & Rimini 1990) add a
universal stochastic localisation. Averaged over the noise, the density matrix obeys a GKSL
equation (Bassi et al., Rev. Mod. Phys. 85, 471, 2013, sec. 3):

    d rho/dt = -i[H, rho] + Gamma sum_k ( P_k rho P_k - 1/2 {P_k, rho} ),

with P_k the projectors on the "pointer" (position-like) states of the collapsing subsystem. For a
rigid body of N nucleons whose two pointer positions differ by dx, the effective rate is

    Gamma = lambda N (1 - exp(-dx^2 / (4 r_C^2)))      (simplest GRW form, N nucleons moving together;
                                                         CSL enhances this ~N^2 for dense matter -- not used here),

lambda ~ 1e-16 s^-1 (GRW) and r_C = 1e-7 m. ``grw_rate`` returns this number; the model itself
only needs Gamma per subsystem.

Premises: collapse is universal and acts on the pointer basis of EVERY subsystem listed (not under
anyone's control); the averaged dynamics is linear (GKSL), so no-signalling follows from the same
argument as in standard QM -- here it is computed, not assumed. ``unravel`` produces individual
quantum-jump trajectories (Dalibard, Castin & Molmer 1992) whose average converges to the GKSL
solution: a single run of the model is stochastic, only its statistics are compared.
"""
from __future__ import annotations

import math
from dataclasses import replace
from typing import Mapping, Sequence

import numpy as np
from scipy.linalg import expm

from ..evolution import Branch, Scenario, history_trajectory
from ..linalg import dagger
from .base import PhysicalModel


def grw_rate(n_nucleons: float, dx: float, lam: float = 1e-16, r_c: float = 1e-7) -> float:
    """GRW localisation rate (s^-1) of a superposition of two positions dx apart (metres)."""
    return float(lam * n_nucleons * (1 - math.exp(-dx * dx / (4 * r_c * r_c))))


def pointer_dissipators(rates: Mapping[str, float], dims: Mapping[str, int]) -> list[tuple]:
    out = []
    for name, gamma in rates.items():
        d = dims[name]
        for k in range(d):
            p = np.zeros((d, d), dtype=complex)
            p[k, k] = 1.0
            out.append((float(gamma), p, name))
    return out


class CollapseModel(PhysicalModel):
    linear = True
    references = ("Ghirardi, Rimini & Weber, PRD 34, 470 (1986)", "Pearle, PRA 39, 2277 (1989)",
                  "Bassi et al., RMP 85, 471 (2013)", "Dalibard, Castin & Molmer, PRL 68, 580 (1992)")

    def __init__(self, rates: Mapping[str, float], name: str = "collapse_grw_effective") -> None:
        self.rates = dict(rates)
        self.name = name
        self.premises = (
            "universal spontaneous localisation of the pointer states of: "
            + ", ".join(f"{k} (Gamma = {v:g})" for k, v in self.rates.items()),
            "noise-averaged dynamics is GKSL with L_k = sqrt(Gamma) P_k (pointer projectors)",
            "otherwise standard quantum mechanics (Born rule, instruments, tensor-product locality)",
        )

    def scenario(self, scenario: Scenario) -> Scenario:
        dims = dict(scenario.space.items)
        missing = [k for k in self.rates if k not in dims]
        if missing:
            raise ValueError(f"collapsing subsystems {missing} are not in the scenario")
        return replace(scenario, dissipators=list(scenario.dissipators) + pointer_dissipators(self.rates, dims))

    def branches(self, scenario: Scenario, times: Sequence[float], *, max_step: float = 1e-2) -> list[list[Branch]]:
        return history_trajectory(self.scenario(scenario), times, max_step=max_step)


def unravel(scenario: Scenario, psi0: np.ndarray, t_end: float, n_traj: int, rng: np.random.Generator,
            dt: float = 1e-3) -> np.ndarray:
    """Average of quantum-jump trajectories rho(t_end) = E |psi><psi| for a time-independent GKSL
    scenario without events (first-order jump algorithm: jump probability dt sum_k g_k |L_k psi|^2)."""
    if scenario.events():
        raise ValueError("the unravelling here is for event-free scenarios")
    lind = scenario.lindbladian()
    if lind.time_dependent:
        raise ValueError("time-independent scenarios only")
    h = lind.hamiltonian.matrix(0.0)
    jumps = [(g, l) for g, l in lind.jumps(0.0) if g > 0]
    h_eff = h - 0.5j * sum(g * dagger(l) @ l for g, l in jumps)
    step = expm(-1j * h_eff * dt)
    n_steps = int(round(t_end / dt))
    d = len(psi0)
    acc = np.zeros((d, d), dtype=complex)
    for _ in range(n_traj):
        psi = np.asarray(psi0, dtype=complex).copy()
        for _ in range(n_steps):
            rates = np.array([g * np.vdot(l @ psi, l @ psi).real for g, l in jumps])
            total = rates.sum() * dt
            if rng.random() < total:
                k = int(np.searchsorted(np.cumsum(rates) / rates.sum(), rng.random(), side="right"))
                psi = jumps[min(k, len(jumps) - 1)][1] @ psi
            else:
                psi = step @ psi
            psi = psi / np.linalg.norm(psi)
        acc += np.outer(psi, psi.conj())
    return acc / n_traj
