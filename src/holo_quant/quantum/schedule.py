"""Experimental schedule: what Alice does and which basis Bob uses for every pair.

Alice's choices come from her stream ('alice_choice'), Bob's bases from his own stream
('bob_basis'), so Bob's basis sequence is statistically and literally independent of Alice.

Designs
-------
* ``per_pair`` — Alice's condition is drawn independently for every pair.
* ``blocks``   — Alice encodes a "message": one condition per block of ``block_size``
  consecutive pairs. The block sequence is random, so block position carries no label.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Sequence

import numpy as np

from ..rng import RngStreams
from .bases import MeasurementBasis, get_basis
from .gates import UnitarySpec


@dataclass(frozen=True)
class AliceCondition:
    """One of Alice's options: a local unitary, optionally followed by a measurement."""

    name: str
    unitary: UnitarySpec = field(default_factory=lambda: UnitarySpec("I"))
    basis: MeasurementBasis | None = None

    @property
    def measures(self) -> bool:
        return self.basis is not None


def _freeze(a, dtype) -> np.ndarray:
    a = np.array(a, dtype=dtype, copy=True)
    a.setflags(write=False)
    return a


@dataclass(frozen=True, eq=False)
class Schedule:
    conditions: tuple[AliceCondition, ...]
    label: np.ndarray                    # int16 condition index per pair
    bob_bases: tuple[MeasurementBasis, ...]
    bob_basis: np.ndarray                # uint8 index into bob_bases
    block_id: np.ndarray                 # int64

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        set_(self, "conditions", tuple(self.conditions))
        set_(self, "bob_bases", tuple(get_basis(b) for b in self.bob_bases))
        set_(self, "label", _freeze(self.label, np.int16))
        set_(self, "bob_basis", _freeze(self.bob_basis, np.uint8))
        set_(self, "block_id", _freeze(self.block_id, np.int64))
        n = self.label.shape[0]
        if self.bob_basis.shape[0] != n or self.block_id.shape[0] != n:
            raise ValueError("schedule arrays must have equal length")
        if not self.conditions or not self.bob_bases:
            raise ValueError("schedule needs at least one Alice condition and one Bob basis")
        if len({c.name for c in self.conditions}) != len(self.conditions):
            raise ValueError("Alice condition names must be unique")
        if len({b.name for b in self.bob_bases}) != len(self.bob_bases):
            raise ValueError("Bob basis names must be unique")
        if n and (self.label.min() < 0 or self.label.max() >= len(self.conditions)):
            raise ValueError("label outside the condition catalog")
        if n and self.bob_basis.max() >= len(self.bob_bases):
            raise ValueError("bob_basis outside the basis catalog")

    def __len__(self) -> int:
        return int(self.label.shape[0])

    def alice_measures(self) -> np.ndarray:
        flags = np.array([c.measures for c in self.conditions], dtype=bool)
        return flags[self.label]

    def alice_catalogs(self) -> tuple[tuple[UnitarySpec, ...], np.ndarray, tuple[MeasurementBasis, ...], np.ndarray]:
        """Unique unitaries / bases (in condition order) and their per-condition indices."""
        unitaries: list[UnitarySpec] = []
        bases: list[MeasurementBasis] = []
        u_of_c, b_of_c = [], []
        for c in self.conditions:
            if c.unitary not in unitaries:
                unitaries.append(c.unitary)
            u_of_c.append(unitaries.index(c.unitary))
            if c.basis is None:
                b_of_c.append(-1)
            else:
                if c.basis not in bases:
                    bases.append(c.basis)
                b_of_c.append(bases.index(c.basis))
        return tuple(unitaries), np.array(u_of_c, dtype=np.int16), tuple(bases), np.array(b_of_c, dtype=np.int16)

    def alice_arrays(self) -> tuple[np.ndarray, tuple[str, ...], np.ndarray, tuple[str, ...]]:
        """Per-event (unitary index, unitary labels, basis index or -1, basis names)."""
        unitaries, u_of_c, bases, b_of_c = self.alice_catalogs()
        return (
            u_of_c[self.label],
            tuple(u.label for u in unitaries),
            b_of_c[self.label],
            tuple(b.name for b in bases),
        )

    def with_single_condition(self, condition: AliceCondition) -> "Schedule":
        """Same Bob bases and blocks, but Alice always does ``condition`` (control schedules)."""
        return replace(self, conditions=(condition,), label=np.zeros(len(self), dtype=np.int16))


def draw_alice_labels(
    streams: RngStreams,
    n_pairs: int,
    n_conditions: int,
    *,
    design: str = "per_pair",
    block_size: int = 250,
    balanced: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    rng = streams.get("alice_choice")
    if design == "per_pair":
        if balanced:
            label = rng.permutation(np.arange(n_pairs) % n_conditions)
        else:
            label = rng.integers(0, n_conditions, n_pairs)
        return label.astype(np.int16), np.arange(n_pairs, dtype=np.int64)
    if design == "blocks":
        if n_pairs % block_size:
            raise ValueError(f"n_pairs={n_pairs} is not a multiple of block_size={block_size}")
        n_blocks = n_pairs // block_size
        if balanced:
            block_labels = rng.permutation(np.arange(n_blocks) % n_conditions)
        else:
            block_labels = rng.integers(0, n_conditions, n_blocks)
        label = np.repeat(block_labels, block_size).astype(np.int16)
        block_id = np.repeat(np.arange(n_blocks, dtype=np.int64), block_size)
        return label, block_id
    raise ValueError(f"unknown design {design!r}")


def draw_bob_bases(streams: RngStreams, n_pairs: int, n_bases: int) -> np.ndarray:
    """Bob's independent, uniformly random basis choice for every pair."""
    return streams.get("bob_basis").integers(0, n_bases, n_pairs).astype(np.uint8)


def build_schedule(
    n_pairs: int,
    conditions: Sequence[AliceCondition],
    bob_bases: Sequence["str | MeasurementBasis"],
    streams: RngStreams,
    *,
    design: str = "per_pair",
    block_size: int = 250,
    balanced: bool = True,
) -> Schedule:
    conditions = tuple(conditions)
    bob_bases = tuple(get_basis(b) for b in bob_bases)
    if n_pairs <= 0:
        raise ValueError("n_pairs must be positive")
    label, block_id = draw_alice_labels(
        streams, n_pairs, len(conditions), design=design, block_size=block_size, balanced=balanced
    )
    bob_basis = draw_bob_bases(streams, n_pairs, len(bob_bases))
    return Schedule(conditions=conditions, label=label, bob_bases=bob_bases, bob_basis=bob_basis, block_id=block_id)
