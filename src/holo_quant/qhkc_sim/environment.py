"""Environments (QuantumEnvironment): Markovian baths and explicit environment modes with memory.

thermal_relaxation(on, T1, T2, n_th) -> GKSL dissipators (Breuer & Petruccione 2002, sec. 3.4.6):
    L_- = sigma_-  rate gamma1 (n_th + 1),   L_+ = sigma_+  rate gamma1 n_th,   gamma1 = 1 / T1,
    L_z = Z        rate gamma_phi / 2,       gamma_phi = 1/T2 - gamma1 (2 n_th + 1)/2  (>= 0).
    Excited population relaxes to n_th / (2 n_th + 1); coherence decays as exp(-t / T2).

pseudomode(qubit, mode, gamma0, lam) -> explicit damped mode (Garraway 1997): the qubit couples to
    a mode with H = Omega (sigma_+ a + sigma_- a^+), Omega^2 = gamma0 lam / 2, and the mode decays
    with L = a at rate 2 lam. This reproduces EXACTLY the damped Jaynes-Cummings model with a
    Lorentzian spectral density at zero temperature (Breuer & Petruccione 2002, sec. 10.1):
        c1(t) = c1(0) G(t),  G(t) = exp(-lam t/2) [cosh(d t/2) + (lam/d) sinh(d t/2)],
        d = sqrt(lam^2 - 2 gamma0 lam);
    gamma0 > lam/2 (strong coupling): oscillating |G| -> information back-flow (memory).
    Single excitation: n_max = 1 is exact.

shared_mode(mode, qubits, g, kappa) -> ONE mode coupled to several qubits (e.g. Alice's and Bob's).
    This is a physical channel between them (not an entanglement effect); it is flagged as
    shared so that experiments can never mistake it for one.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .operators import SIGMA_MINUS, SIGMA_PLUS, Z, destroy
from .space import as_names


def thermal_relaxation(on: str, t1: float, t2: float | None = None, n_th: float = 0.0) -> list[tuple]:
    g1 = 1.0 / float(t1)
    out = [(g1 * (n_th + 1), SIGMA_MINUS, on)]
    if n_th > 0:
        out.append((g1 * n_th, SIGMA_PLUS, on))
    if t2 is not None:
        g_phi = 1.0 / float(t2) - g1 * (2 * n_th + 1) / 2
        if g_phi < -1e-12:
            raise ValueError("T2 cannot exceed 2 T1 / (2 n_th + 1)")
        if g_phi > 0:
            out.append((g_phi / 2, Z, on))
    return out


def pure_dephasing(on: str, gamma_phi: float) -> list[tuple]:
    """Coherence decays as exp(-gamma_phi t) (L = Z at rate gamma_phi / 2)."""
    return [(gamma_phi / 2, Z, on)]


@dataclass
class EnvironmentModel:
    """Subsystems to add to the space, Hamiltonian terms, dissipators, and which systems it touches."""

    items: list[tuple[str, int]]
    terms: list[tuple] = field(default_factory=list)          # (coef, op, on, breakpoints, label)
    dissipators: list[tuple] = field(default_factory=list)    # (rate, op, on)
    couples: tuple[str, ...] = ()
    label: str = "environment"

    @property
    def shared(self) -> bool:
        return len(self.couples) > 1

    def vacuum(self):
        from .states import fock, product

        return product(*[fock(name, d - 1, 0) for name, d in self.items])


def pseudomode(qubit: str, mode: str, gamma0: float, lam: float, n_max: int = 1, detuning: float = 0.0) -> EnvironmentModel:
    a = destroy(n_max)
    omega = np.sqrt(gamma0 * lam / 2.0)
    h_int = np.kron(SIGMA_PLUS, a) + np.kron(SIGMA_MINUS, a.conj().T)
    terms = [(omega, h_int, (qubit, mode), (), f"pseudomode coupling {qubit}-{mode}")]
    if detuning:
        terms.append((detuning, (a.conj().T @ a), (mode,), (), f"mode detuning {mode}"))
    return EnvironmentModel([(mode, n_max + 1)], terms, [(2.0 * lam, a, (mode,))], (qubit,),
                            f"pseudomode({gamma0:g}, {lam:g})")


def shared_mode(mode: str, qubits, g: float, kappa: float = 0.0, n_max: int = 1) -> EnvironmentModel:
    qubits = as_names(qubits)
    a = destroy(n_max)
    terms = [(g, np.kron(SIGMA_PLUS, a) + np.kron(SIGMA_MINUS, a.conj().T), (q, mode), (), f"shared coupling {q}-{mode}")
             for q in qubits]
    diss = [(kappa, a, (mode,))] if kappa > 0 else []
    return EnvironmentModel([(mode, n_max + 1)], terms, diss, qubits, f"shared_mode({g:g}, {kappa:g})")


def damped_jc_amplitude(t, gamma0: float, lam: float) -> np.ndarray:
    """Analytic G(t) of the damped Jaynes-Cummings model (resonant, Lorentzian, T = 0)."""
    t = np.asarray(t, dtype=float)
    d = np.sqrt(complex(lam * lam - 2.0 * gamma0 * lam))
    if abs(d) < 1e-12:
        return np.exp(-lam * t / 2) * (1 + lam * t / 2)
    return np.real_if_close(np.exp(-lam * t / 2) * (np.cosh(d * t / 2) + (lam / d) * np.sinh(d * t / 2)))
