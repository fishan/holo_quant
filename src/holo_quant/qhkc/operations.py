"""Physical operations of QHKC: sources, Alice's local instruments, Bob's local measurements.

Conventions of the quantum core (``holo_quant.quantum``): qubit 0 = Alice, qubit 1 = Bob; a
measurement outcome index 0 <-> eigenvalue +1. Bob's outcome is reported as b = +1 / -1.

An *instrument* is {outcome k -> Kraus operators}; sum over all k and Kraus K^dagger K = I (trace
preserving). Alice's instruments act on qubit 0 only; their outcomes go to the HIDDEN record.
A unitary or a channel is an instrument with one outcome. Bob's measurement is a two-outcome
instrument on qubit 1 with strength eta: eta = 1 projective, 0 < eta < 1 weak (Kraus
M_+- = sqrt((I +- eta n.sigma) / 2)), so repeated monitoring with back-action can be modelled.

``SENSITIVITY_FAMILIES`` act on BOB's qubit. They are not operations Alice can perform (they are
non-local for her); they exist only to show that the no-signalling checks and the decoders do
detect a dependence when the model contains one. They are kept apart from ``ALICE_FAMILIES``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..quantum.bases import MeasurementBasis
from ..quantum.channels import amplitude_damping, dephasing
from ..quantum.gates import rotation
from ..quantum.linalg import CDTYPE, I2, SX, SY, SZ, embed
from ..quantum.sources import BellSource
from ..quantum.state import QuantumState

PAULI = {"X": SX, "Y": SY, "Z": SZ}


@dataclass(frozen=True, eq=False)
class Instrument:
    name: str
    outcomes: tuple[tuple[np.ndarray, ...], ...]      # single-qubit Kraus operators per outcome
    qubit: int = 0

    def __post_init__(self) -> None:
        outs = tuple(tuple(np.asarray(k, dtype=CDTYPE) for k in ks) for ks in self.outcomes)
        if not outs or any(not ks for ks in outs):
            raise ValueError("an instrument needs >= 1 outcome with >= 1 Kraus operator")
        object.__setattr__(self, "outcomes", outs)
        if self.completeness_error() > 1e-10:
            raise ValueError(f"{self.name}: not trace preserving (error {self.completeness_error():.2e})")

    @property
    def n_outcomes(self) -> int:
        return len(self.outcomes)

    def completeness_error(self) -> float:
        s = sum(k.conj().T @ k for ks in self.outcomes for k in ks)
        return float(np.max(np.abs(s - I2)))

    def superoperators(self) -> np.ndarray:
        """(n_outcomes, 16, 16): vec(sum_j K rho K^dagger) = S_k vec(rho) for the pair (row-major vec)."""
        out = []
        for ks in self.outcomes:
            s = np.zeros((16, 16), dtype=CDTYPE)
            for k in ks:
                big = embed(k, self.qubit)
                s += np.kron(big, big.conj())
            out.append(s)
        return np.stack(out)

    def channel_superoperator(self) -> np.ndarray:
        """The non-selective map (outcome forgotten)."""
        return self.superoperators().sum(axis=0)


def unitary(name: str, u: np.ndarray, qubit: int = 0) -> Instrument:
    return Instrument(name, ((u,),), qubit)


def channel(name: str, kraus, qubit: int = 0) -> Instrument:
    return Instrument(name, (tuple(kraus),), qubit)


def projective(name: str, basis: str, qubit: int = 0) -> Instrument:
    p0, p1 = MeasurementBasis.preset(basis).projectors()
    return Instrument(name, ((p0,), (p1,)), qubit)


def weak(name: str, basis: str, eta: float, qubit: int = 0) -> Instrument:
    """Two-outcome measurement of n.sigma with strength eta in (0, 1]; outcome 0 <-> +1."""
    eta = float(eta)
    if not 0.0 < eta <= 1.0:
        raise ValueError("measurement strength eta must lie in (0, 1]")
    p0, p1 = MeasurementBasis.preset(basis).projectors()
    a, b = math.sqrt((1 + eta) / 2), math.sqrt((1 - eta) / 2)
    return Instrument(name, ((a * p0 + b * p1,), (b * p0 + a * p1,)), qubit)


IDLE = unitary("idle", I2)


def _rotation(axis="Z", theta=math.pi / 2):
    g = PAULI[axis.upper()]
    return (unitary(f"R{axis}(+{theta:.4g})", rotation(g, theta)), unitary(f"R{axis}(-{theta:.4g})", rotation(g, -theta)))


def _flip(axis="X"):
    return (unitary("I", I2), unitary(axis.upper(), PAULI[axis.upper()]))


def _projective(plus="Z", minus="X"):
    return (projective(f"M{plus}", plus), projective(f"M{minus}", minus))


def _weak(plus="Z", minus="X", eta=0.5):
    return (weak(f"W{plus}({eta})", plus, eta), weak(f"W{minus}({eta})", minus, eta))


def _dephasing(p=0.5):
    return (unitary("I", I2), channel(f"dephase({p})", dephasing(p)))


def _damping(gamma=0.5):
    return (unitary("I", I2), channel(f"damp({gamma})", amplitude_damping(gamma)))


# family -> (instrument for chip +1, instrument for chip -1); all local on Alice's qubit
ALICE_FAMILIES: dict[str, Callable[..., tuple[Instrument, Instrument]]] = {
    "rotation": _rotation, "flip": _flip, "projective": _projective, "weak": _weak,
    "dephasing": _dephasing, "amplitude_damping": _damping,
}


def _bob_side_damping(gamma=0.2):
    return (unitary("I_B", I2, qubit=1), channel(f"damp_B({gamma})", amplitude_damping(gamma), qubit=1))


def _bob_side_rotation(axis="X", theta=math.pi / 2):
    g = PAULI[axis.upper()]
    return (unitary(f"R{axis}_B(+)", rotation(g, theta), qubit=1), unitary(f"R{axis}_B(-)", rotation(g, -theta), qubit=1))


# NOT Alice's operations: act on Bob's qubit (checker sensitivity only)
SENSITIVITY_FAMILIES: dict[str, Callable[..., tuple[Instrument, Instrument]]] = {
    "bob_side_damping": _bob_side_damping, "bob_side_rotation": _bob_side_rotation,
}


def chip_instruments(family: str, params: dict | None = None, *, sensitivity: bool = False) -> tuple[Instrument, ...]:
    """(idle, chip +1, chip -1) instruments of a family."""
    registry = SENSITIVITY_FAMILIES if sensitivity else ALICE_FAMILIES
    if family not in registry:
        kind = "sensitivity" if sensitivity else "Alice"
        raise ValueError(f"unknown {kind} family {family!r}; available: {tuple(registry)}")
    plus, minus = registry[family](**(params or {}))
    if not sensitivity and (plus.qubit != 0 or minus.qubit != 0):
        raise AssertionError("Alice's instruments must act on qubit 0")      # pragma: no cover
    idle = IDLE if not sensitivity else unitary("idle_B", I2, qubit=1)
    return (idle, plus, minus)


def bob_measurements(bases, eta: float = 1.0) -> tuple[Instrument, ...]:
    return tuple(weak(f"B{b}", b, eta, qubit=1) if eta < 1.0 else projective(f"B{b}", b, qubit=1) for b in bases)


def source_state(kind: str = "phi_plus", alpha: float = math.pi / 4, werner_p: float = 0.0) -> np.ndarray:
    """4x4 density matrix: Bell pair (phi_plus, phi_minus, psi_plus, psi_minus), the partially entangled
    cos(alpha)|00> + sin(alpha)|11> or the product |0>|0> (no entanglement), mixed with white noise."""
    kind = kind.lower()
    if kind in ("phi_plus", "phi_minus", "psi_plus", "psi_minus"):
        rho = np.array(BellSource(kind.upper(), werner_p).create_pair().rho, dtype=CDTYPE)
    else:
        if kind == "partial":
            psi = np.array([math.cos(alpha), 0, 0, math.sin(alpha)], dtype=CDTYPE)
        elif kind == "product":
            psi = np.array([1, 0, 0, 0], dtype=CDTYPE)
        else:
            raise ValueError(f"unknown source {kind!r}")
        rho = (1 - werner_p) * np.outer(psi, psi.conj()) + werner_p * np.eye(4, dtype=CDTYPE) / 4
    QuantumState(rho)                 # validates the density matrix
    rho = np.array(rho, dtype=CDTYPE)
    rho.setflags(write=False)
    return rho
