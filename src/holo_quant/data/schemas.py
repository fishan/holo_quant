"""Typed containers that keep what Bob observes apart from everything hidden.

Three strictly separated layers (separate types, separate files):

* ``BobObservation`` — the ONLY data a decoder (``encoding/``, ``holographic/``) may receive:
  the order of Bob's detections, the basis Bob chose himself and the outcome he saw
  (``NO_CLICK`` = his detector did not fire). No Born probabilities, no Alice labels,
  no wall-clock timestamps, no series identifiers.
* ``GroundTruth`` — Alice's operations, bases, outcomes and experimental labels.
  Used only for analysis after the experiment.
* ``Diagnostics`` — simulator internals (Born probabilities, reduced states, pre-detector
  outcomes). Used only for validation of the simulator itself.

All arrays are copied and made read-only on construction.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

NO_CLICK = -1
BOB_OBSERVATION_FIELDS: tuple[str, ...] = ("event_index", "basis", "outcome", "basis_catalog")


class LeakageError(RuntimeError):
    """Raised when hidden information could reach Bob-side processing."""


def _frozen(value, dtype, name: str, ndim: int) -> np.ndarray:
    arr = np.array(value, dtype=dtype, copy=True)
    if arr.ndim != ndim:
        raise ValueError(f"{name}: expected a {ndim}-D array, got shape {arr.shape}")
    arr.setflags(write=False)
    return arr


def _catalog(values, name: str) -> tuple[str, ...]:
    cat = tuple(str(v) for v in values)
    if len(set(cat)) != len(cat):
        raise ValueError(f"{name} contains duplicate entries: {cat}")
    return cat


def _str_array(cat: tuple[str, ...]) -> np.ndarray:
    return np.array(list(cat), dtype=np.str_)


def _check_index_range(arr: np.ndarray, size: int, name: str, allow_minus_one: bool = False) -> None:
    if arr.size == 0:
        return
    low = -1 if allow_minus_one else 0
    if int(arr.min()) < low or int(arr.max()) >= size:
        raise ValueError(f"{name} contains indices outside [{low}, {size})")


@dataclass(frozen=True, eq=False)
class BobObservation:
    event_index: np.ndarray          # int64: order in which Bob registered the events
    basis: np.ndarray                # uint8: index into basis_catalog (Bob's own choice)
    outcome: np.ndarray              # int8: 0 / 1, NO_CLICK = -1
    basis_catalog: tuple[str, ...]

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        basis = np.asarray(self.basis)
        if basis.size and int(basis.min()) < 0:
            raise ValueError("basis indices must be non-negative")
        set_(self, "event_index", _frozen(self.event_index, np.int64, "event_index", 1))
        set_(self, "basis", _frozen(basis, np.uint8, "basis", 1))
        set_(self, "outcome", _frozen(self.outcome, np.int8, "outcome", 1))
        set_(self, "basis_catalog", _catalog(self.basis_catalog, "basis_catalog"))
        n = self.event_index.shape[0]
        if self.basis.shape[0] != n or self.outcome.shape[0] != n:
            raise ValueError("event_index, basis and outcome must have equal length")
        _check_index_range(self.basis, len(self.basis_catalog), "basis")
        if n and not np.isin(self.outcome, (NO_CLICK, 0, 1)).all():
            raise ValueError("outcome values must be 0, 1 or NO_CLICK (-1)")

    def __len__(self) -> int:
        return int(self.event_index.shape[0])

    @property
    def detected(self) -> np.ndarray:
        return self.outcome != NO_CLICK

    def select(self, index) -> "BobObservation":
        return BobObservation(
            event_index=self.event_index[index],
            basis=self.basis[index],
            outcome=self.outcome[index],
            basis_catalog=self.basis_catalog,
        )

    def counts(self) -> np.ndarray:
        """Counts per Bob basis: columns = [outcome 0, outcome 1, no click]."""
        c = np.zeros((len(self.basis_catalog), 3), dtype=np.int64)
        cat = np.where(self.outcome == NO_CLICK, 2, self.outcome).astype(np.intp)
        np.add.at(c, (self.basis.astype(np.intp), cat), 1)
        return c

    def to_arrays(self) -> dict[str, np.ndarray]:
        return {
            "event_index": self.event_index,
            "basis": self.basis,
            "outcome": self.outcome,
            "basis_catalog": _str_array(self.basis_catalog),
        }

    @classmethod
    def from_arrays(cls, arrays: Mapping[str, np.ndarray]) -> "BobObservation":
        keys = set(arrays.keys())
        if keys != set(BOB_OBSERVATION_FIELDS):
            raise LeakageError(
                f"Bob observation data must contain exactly {BOB_OBSERVATION_FIELDS}; got {sorted(keys)}"
            )
        return cls(
            event_index=arrays["event_index"],
            basis=arrays["basis"],
            outcome=arrays["outcome"],
            basis_catalog=tuple(np.asarray(arrays["basis_catalog"]).tolist()),
        )


@dataclass(frozen=True, eq=False)
class AliceRecord:
    unitary: np.ndarray              # int16: index into unitary_catalog
    unitary_catalog: tuple[str, ...]
    basis: np.ndarray                # int16: index into basis_catalog, -1 = Alice did not measure
    basis_catalog: tuple[str, ...]
    outcome: np.ndarray              # int8: 0 / 1, -1 = not measured or not detected

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        set_(self, "unitary", _frozen(self.unitary, np.int16, "alice.unitary", 1))
        set_(self, "basis", _frozen(self.basis, np.int16, "alice.basis", 1))
        set_(self, "outcome", _frozen(self.outcome, np.int8, "alice.outcome", 1))
        set_(self, "unitary_catalog", _catalog(self.unitary_catalog, "unitary_catalog"))
        set_(self, "basis_catalog", _catalog(self.basis_catalog, "alice basis_catalog"))
        n = self.unitary.shape[0]
        if self.basis.shape[0] != n or self.outcome.shape[0] != n:
            raise ValueError("AliceRecord arrays must have equal length")
        _check_index_range(self.unitary, len(self.unitary_catalog), "alice.unitary")
        _check_index_range(self.basis, len(self.basis_catalog), "alice.basis", allow_minus_one=True)
        if n and not np.isin(self.outcome, (-1, 0, 1)).all():
            raise ValueError("alice.outcome values must be 0, 1 or -1")
        if np.any((self.basis < 0) & (self.outcome >= 0)):
            raise ValueError("Alice has an outcome for an event in which she did not measure")

    def __len__(self) -> int:
        return int(self.unitary.shape[0])

    @property
    def measured(self) -> np.ndarray:
        return self.basis >= 0


@dataclass(frozen=True, eq=False)
class GroundTruth:
    alice: AliceRecord
    block_id: np.ndarray             # int64: message block of each event
    label: np.ndarray                # int16: hidden experimental condition (what a decoder would try to infer)
    label_names: tuple[str, ...]
    series_id: str

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        set_(self, "block_id", _frozen(self.block_id, np.int64, "block_id", 1))
        set_(self, "label", _frozen(self.label, np.int16, "label", 1))
        set_(self, "label_names", _catalog(self.label_names, "label_names"))
        set_(self, "series_id", str(self.series_id))
        n = len(self.alice)
        if self.block_id.shape[0] != n or self.label.shape[0] != n:
            raise ValueError("GroundTruth arrays must have equal length")
        _check_index_range(self.label, len(self.label_names), "label")

    def __len__(self) -> int:
        return len(self.alice)

    def to_arrays(self) -> dict[str, np.ndarray]:
        return {
            "alice_unitary": self.alice.unitary,
            "alice_unitary_catalog": _str_array(self.alice.unitary_catalog),
            "alice_basis": self.alice.basis,
            "alice_basis_catalog": _str_array(self.alice.basis_catalog),
            "alice_outcome": self.alice.outcome,
            "block_id": self.block_id,
            "label": self.label,
            "label_names": _str_array(self.label_names),
            "series_id": np.array(self.series_id, dtype=np.str_),
        }

    @classmethod
    def from_arrays(cls, arrays: Mapping[str, np.ndarray]) -> "GroundTruth":
        alice = AliceRecord(
            unitary=arrays["alice_unitary"],
            unitary_catalog=tuple(np.asarray(arrays["alice_unitary_catalog"]).tolist()),
            basis=arrays["alice_basis"],
            basis_catalog=tuple(np.asarray(arrays["alice_basis_catalog"]).tolist()),
            outcome=arrays["alice_outcome"],
        )
        return cls(
            alice=alice,
            block_id=arrays["block_id"],
            label=arrays["label"],
            label_names=tuple(np.asarray(arrays["label_names"]).tolist()),
            series_id=str(np.asarray(arrays["series_id"]).item()),
        )


DIAGNOSTIC_FIELDS: tuple[str, ...] = (
    "p_bob",
    "p_alice",
    "p_joint",
    "p_bob_given_alice",
    "rho_b",
    "bob_true_outcome",
    "alice_true_outcome",
)


@dataclass(frozen=True, eq=False)
class Diagnostics:
    p_bob: np.ndarray               # (n, 2)    Bob's marginal Born probabilities (before detector)
    p_alice: np.ndarray             # (n, 2)    Alice's marginal Born probabilities (NaN: no measurement)
    p_joint: np.ndarray             # (n, 2, 2) P(a, b) (NaN: Alice did not measure)
    p_bob_given_alice: np.ndarray   # (n, 2, 2) P(b | a) from Lueders-collapsed Bob states
    rho_b: np.ndarray               # (n, 2, 2) Bob's reduced density matrix (NaN for classical sources)
    bob_true_outcome: np.ndarray    # (n,)      outcome before readout errors / loss
    alice_true_outcome: np.ndarray  # (n,)      -1 where Alice did not measure

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        set_(self, "p_bob", _frozen(self.p_bob, np.float64, "p_bob", 2))
        set_(self, "p_alice", _frozen(self.p_alice, np.float64, "p_alice", 2))
        set_(self, "p_joint", _frozen(self.p_joint, np.float64, "p_joint", 3))
        set_(self, "p_bob_given_alice", _frozen(self.p_bob_given_alice, np.float64, "p_bob_given_alice", 3))
        set_(self, "rho_b", _frozen(self.rho_b, np.complex128, "rho_b", 3))
        set_(self, "bob_true_outcome", _frozen(self.bob_true_outcome, np.int8, "bob_true_outcome", 1))
        set_(self, "alice_true_outcome", _frozen(self.alice_true_outcome, np.int8, "alice_true_outcome", 1))
        n = self.bob_true_outcome.shape[0]
        for name in DIAGNOSTIC_FIELDS:
            if getattr(self, name).shape[0] != n:
                raise ValueError(f"Diagnostics.{name} has inconsistent length")

    def __len__(self) -> int:
        return int(self.bob_true_outcome.shape[0])

    def to_arrays(self) -> dict[str, np.ndarray]:
        return {name: getattr(self, name) for name in DIAGNOSTIC_FIELDS}

    @classmethod
    def from_arrays(cls, arrays: Mapping[str, np.ndarray]) -> "Diagnostics":
        return cls(**{name: arrays[name] for name in DIAGNOSTIC_FIELDS})


@dataclass(frozen=True, eq=False)
class PairBatch:
    """Everything one experimental series produced, kept in separate layers."""

    bob: BobObservation
    truth: GroundTruth
    diag: Diagnostics
    source: str
    synthetic_leak: bool = False  # True ONLY for the deliberately signalling positive control

    def __post_init__(self) -> None:
        n = len(self.bob)
        if len(self.truth) != n or len(self.diag) != n:
            raise ValueError("bob, truth and diag must describe the same number of events")

    def __len__(self) -> int:
        return len(self.bob)
