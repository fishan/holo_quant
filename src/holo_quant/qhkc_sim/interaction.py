"""Physical actions (QuantumInteraction): drive pulses, timed operations, couplings, party protocols.

Pulse (rotating frame, resonant drive; Allen & Eberly 1975):
    H(t) = 1/2 Omega(t) n.sigma + 1/2 Delta Z     for t in [t_start, t_start + duration)
with envelope Omega(t) of shape
    square  : Omega0
    cosine  : Omega0 sin^2(pi s),                       s = (t - t_start) / duration
    gaussian: Omega0 exp(-(s - 1/2)^2 / (2 w^2)), w = 1/6 (truncated at +-3 sigma)
Without detuning all H(t) commute and U = exp(-i theta n.sigma / 2) with the pulse area
theta = int Omega dt ("area theorem"); duration and intensity enter only through theta then.
With detuning they enter separately (Rabi formula) -- both are tested.

A Coupling (e.g. exchange J Z(x)Z between Alice's and Bob's qubits) is a NON-LOCAL physical
interaction. It is allowed in scenarios but always reported as such: any Alice -> Bob effect it
produces is a physical channel, not an effect of entanglement.

A Protocol belongs to one party and may only touch that party's subsystems (``check_locality``):
pulses, instantaneous operations, and time-windowed local Hamiltonian terms / dissipators (e.g.
Alice switching on the coupling of her qubit to her own mode, or continuous monitoring of her
qubit as a dephasing rate during a window).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .channels import Channel, Instrument
from .dynamics import mark
from .linalg import CDTYPE
from .operators import X, Y, Z, pauli_vector
from .space import as_names

SHAPES = ("square", "cosine", "gaussian")
_W = 1.0 / 6.0


class LocalityError(ValueError):
    """A party's protocol touches a subsystem that is not that party's."""


@dataclass(frozen=True)
class Pulse:
    amplitude: float
    t_start: float
    duration: float
    axis: object = "x"
    shape: str = "square"
    detuning: float = 0.0
    label: str = "pulse"

    def __post_init__(self) -> None:
        if self.duration <= 0:
            raise ValueError("pulse duration must be positive")
        if self.shape not in SHAPES:
            raise ValueError(f"unknown pulse shape {self.shape!r}; available: {SHAPES}")

    @property
    def t_end(self) -> float:
        return self.t_start + self.duration

    def _s(self, t: float) -> float | None:
        s = (float(t) - self.t_start) / self.duration
        return s if 0.0 <= s < 1.0 else None

    def envelope(self, t: float) -> float:
        s = self._s(t)
        if s is None:
            return 0.0
        if self.shape == "square":
            return float(self.amplitude)
        if self.shape == "cosine":
            return float(self.amplitude * math.sin(math.pi * s) ** 2)
        return float(self.amplitude * math.exp(-((s - 0.5) ** 2) / (2 * _W * _W)))

    def area(self) -> float:
        if self.shape == "square":
            return self.amplitude * self.duration
        if self.shape == "cosine":
            return self.amplitude * self.duration / 2
        return self.amplitude * self.duration * _W * math.sqrt(2 * math.pi) * math.erf(1 / (2 * math.sqrt(2) * _W))

    def terms(self, on) -> list[tuple]:
        bps = (self.t_start, self.t_end)
        drive = mark(lambda t, p=self: 0.5 * p.envelope(t), piecewise_constant=self.shape == "square", support=bps)
        out = [(drive, pauli_vector(self.axis), on, bps, self.label)]
        if self.detuning:
            det = mark(lambda t, p=self: 0.5 * p.detuning if p._s(t) is not None else 0.0, piecewise_constant=True)
            out.append((det, Z, on, bps, f"{self.label}:detuning"))
        return out


@dataclass(frozen=True)
class Coupling:
    terms: tuple
    subsystems: tuple[str, ...]
    label: str = "coupling"


def exchange(j: float, a: str, b: str, kind: str = "zz") -> Coupling:
    """J Z(x)Z ('zz'), J X(x)X ('xx'), J/2 (XX + YY) ('xy', excitation exchange), J (XX + YY + ZZ) ('heisenberg')."""
    ops = {"zz": np.kron(Z, Z), "xx": np.kron(X, X), "xy": 0.5 * (np.kron(X, X) + np.kron(Y, Y)),
           "heisenberg": np.kron(X, X) + np.kron(Y, Y) + np.kron(Z, Z)}
    if kind not in ops:
        raise ValueError(f"unknown coupling {kind!r}")
    return Coupling(((float(j), ops[kind].astype(CDTYPE), (a, b), (), f"exchange_{kind}({j:g})"),), (a, b),
                    f"exchange_{kind}({j:g}) {a}-{b}")


@dataclass(frozen=True)
class TimedOperation:
    """An instantaneous operation at a time: unitary matrix, Channel or Instrument."""

    time: float
    operation: object
    on: tuple
    party: str
    label: str = ""

    def instrument(self) -> Instrument:
        op = self.operation
        if isinstance(op, Instrument):
            return op
        if isinstance(op, Channel):
            return Instrument([op], name=op.name)
        u = np.asarray(op, dtype=CDTYPE)
        return Instrument([Channel([u])], name=self.label or "unitary")


def window(value: float, t_start: float, t_end: float):
    """Piecewise-constant coefficient: ``value`` on [t_start, t_end), 0 elsewhere (with breakpoints)."""
    if t_end <= t_start:
        raise ValueError("empty window")
    f = lambda t, v=float(value), a=float(t_start), b=float(t_end): v if a <= t < b else 0.0   # noqa: E731
    return mark(f, piecewise_constant=True), (t_start, t_end)


@dataclass
class Protocol:
    """Everything one party does: pulses [(Pulse, on)], timed operations, local Hamiltonian terms
    (coef, op, on[, breakpoints, label]) and local dissipators (rate, L, on[, breakpoints])."""

    party: str
    subsystems: tuple[str, ...]
    pulses: list = field(default_factory=list)
    operations: list = field(default_factory=list)
    hamiltonian: list = field(default_factory=list)
    dissipators: list = field(default_factory=list)
    label: str = ""

    def __post_init__(self) -> None:
        self.subsystems = as_names(self.subsystems)
        self.operations = [op if isinstance(op, TimedOperation) else TimedOperation(op[0], op[1], as_names(op[2]),
                                                                                     self.party, *op[3:])
                           for op in self.operations]
        self.pulses = [(p, as_names(on)) for p, on in self.pulses]

    def check_locality(self) -> None:
        allowed = set(self.subsystems)
        for p, on in self.pulses:
            if not set(on) <= allowed:
                raise LocalityError(f"{self.party}: pulse {p.label} acts on {on}, outside {self.subsystems}")
        for op in self.operations:
            if not set(as_names(op.on)) <= allowed:
                raise LocalityError(f"{self.party}: operation {op.label} acts on {op.on}, outside {self.subsystems}")
        for kind, items in (("Hamiltonian term", self.hamiltonian), ("dissipator", self.dissipators)):
            for t in items:
                if not set(as_names(t[2])) <= allowed:
                    raise LocalityError(f"{self.party}: {kind} acts on {as_names(t[2])}, outside {self.subsystems}")

    def terms(self) -> list[tuple]:
        return [t for p, on in self.pulses for t in p.terms(on)] + [tuple(t) for t in self.hamiltonian]

    def events(self) -> list[TimedOperation]:
        return [TimedOperation(op.time, op.operation, as_names(op.on), self.party, op.label) for op in self.operations]


def idle(party: str, subsystems: Sequence[str]) -> Protocol:
    return Protocol(party, tuple(subsystems))
