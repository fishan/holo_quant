"""Measurements as instruments: projective, POVM (Lueders form), weak, sequential; sampling.

* projective(vectors)        : branches |v_k><v_k| (orthonormal basis).
* observable(obs)            : spectral projectors, outcomes ordered by decreasing eigenvalue
                               (qubit: outcome 0 <-> +1, as v1).
* pauli_measurement(n)       : (I +- n.sigma)/2.
* povm(effects)              : Lueders instrument K_k = sqrt(E_k) (Davies 1976; Peres 1993 ch. 9).
* weak(n, eta)               : M_+- = sqrt((I +- eta n.sigma)/2) = a P_+- + b P_-+,
                               a = sqrt((1+eta)/2), b = sqrt((1-eta)/2) (Jacobs & Steck 2006).
* trine(), sic()             : qubit POVMs with 3 and 4 outcomes (Renes et al. 2004 for SIC).

``sample`` draws ONE uniform number from the caller's stream and returns the outcome and the
normalised post-measurement state; it never looks at anything but the state and the instrument.
Records carry a time stamp (``MeasurementRecord``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .channels import Channel, Instrument
from .linalg import CDTYPE, sqrtm_psd
from .operators import I2, axis_vector, pauli_vector, projector


def projective(vectors: Sequence[np.ndarray], labels=None, name: str = "projective") -> Instrument:
    vs = [np.asarray(v, dtype=CDTYPE).reshape(-1) for v in vectors]
    gram = np.array([[np.vdot(a, b) for b in vs] for a in vs])
    if not np.allclose(gram, np.eye(len(vs)), atol=1e-9):
        raise ValueError("projective measurement needs an orthonormal basis")
    return Instrument([Channel([projector(v)], check=False, trace_preserving=False) for v in vs], labels, name)


def observable(obs: np.ndarray, name: str = "observable", decimals: int = 9) -> Instrument:
    """Spectral measurement of a Hermitian operator; degenerate eigenvalues share one projector."""
    obs = np.asarray(obs, dtype=CDTYPE)
    w, v = np.linalg.eigh(0.5 * (obs + obs.conj().T))
    values = sorted(set(np.round(w, decimals)), reverse=True)
    branches = []
    for val in values:
        cols = v[:, np.isclose(w, val, atol=10.0 ** -decimals)]
        branches.append(Channel([cols @ cols.conj().T], check=False, trace_preserving=False))
    return Instrument(branches, [float(x) for x in values], name)


def pauli_measurement(axis, name: str | None = None) -> Instrument:
    s = pauli_vector(axis)
    return Instrument([Channel([(I2 + s) / 2], check=False, trace_preserving=False),
                       Channel([(I2 - s) / 2], check=False, trace_preserving=False)], (+1, -1),
                      name or f"pauli{tuple(float(x) for x in np.round(axis_vector(axis), 3))}")


def povm(effects: Sequence[np.ndarray], labels=None, name: str = "povm") -> Instrument:
    return Instrument([Channel([sqrtm_psd(np.asarray(e, dtype=CDTYPE))], check=False, trace_preserving=False)
                       for e in effects], labels, name)


def weak(axis, eta: float, name: str | None = None) -> Instrument:
    eta = float(eta)
    if not 0.0 < eta <= 1.0:
        raise ValueError("measurement strength eta must lie in (0, 1]")
    s = pauli_vector(axis)
    pp, pm = (I2 + s) / 2, (I2 - s) / 2
    a, b = math.sqrt((1 + eta) / 2), math.sqrt((1 - eta) / 2)
    return Instrument([Channel([a * pp + b * pm], check=False, trace_preserving=False),
                       Channel([b * pp + a * pm], check=False, trace_preserving=False)], (+1, -1),
                      name or f"weak(eta={eta:g})")


def trine(name: str = "trine") -> Instrument:
    """E_k = (2/3)|psi_k><psi_k|, psi_k at Bloch angles 0, 120, 240 degrees in the x-z plane."""
    effects = []
    for k in range(3):
        th = 2 * math.pi * k / 3
        effects.append((2 / 3) * 0.5 * (I2 + pauli_vector((math.sin(th), 0.0, math.cos(th)))))
    return povm(effects, name=name)


def sic(name: str = "sic") -> Instrument:
    """Qubit SIC-POVM: E_k = (1/4)(I + n_k.sigma), n_k = tetrahedron vertices."""
    ns = np.array([[0, 0, 1], [2 * math.sqrt(2) / 3, 0, -1 / 3], [-math.sqrt(2) / 3, math.sqrt(2 / 3), -1 / 3],
                   [-math.sqrt(2) / 3, -math.sqrt(2 / 3), -1 / 3]])
    return povm([0.25 * (I2 + pauli_vector(n)) for n in ns], name=name)


@dataclass(frozen=True)
class MeasurementRecord:
    time: float
    party: str
    setting: str
    outcome: int
    label: object = None


def sample(rho, instrument: Instrument, on, rng: np.random.Generator):
    """(outcome index, normalised post-measurement state). One uniform draw from ``rng``."""
    p = instrument.probabilities(rho, on)
    total = p.sum()
    u = rng.random()
    k = int(min(np.searchsorted(np.cumsum(p) / total, u, side="right"), len(p) - 1))
    return k, instrument.update(rho, k, on)


def sequential(rho, steps: Sequence[tuple], rng: np.random.Generator) -> tuple[list[MeasurementRecord], object]:
    """steps: (time, party, instrument, on). Applied in time order; returns records and final state."""
    records = []
    for time, party, inst, on in sorted(steps, key=lambda s: s[0]):
        k, rho = sample(rho, inst, on, rng)
        records.append(MeasurementRecord(float(time), str(party), inst.name, k, inst.labels[k]))
    return records, rho
