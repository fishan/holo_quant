"""What Bob has: his own local record (``BobView``) and the protocol agreed in advance (``Protocol``).

This module is the ONLY input of Bob's decoders (``decoders.py`` imports nothing else from the
package except the keys). It contains no field and no reference that could carry Alice's symbol,
her chips, her outcomes, a seed or the scenario name. ``BobView.slot`` is the agreed clock
(0 .. N-1, identical for every scenario), ``basis`` is Bob's own basis choice and ``outcome`` his
result b = +1 / -1.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from .keys import BinaryKeys


class LeakageError(RuntimeError):
    """A decoder received something other than Bob's view, or a view carries forbidden content."""


def _frozen(a, dtype) -> np.ndarray:
    out = np.array(a, dtype=dtype, copy=True)
    out.setflags(write=False)
    return out


@dataclass(frozen=True, eq=False)
class BobView:
    slot: np.ndarray                  # int64: agreed clock, 0 .. N-1
    basis: np.ndarray                 # uint8: index into basis_catalog (Bob's own schedule)
    outcome: np.ndarray               # int8: +1 / -1
    basis_catalog: tuple[str, ...]
    synthetic: bool = False           # True ONLY for the planted positive control (not physics)

    FIELDS: ClassVar[tuple[str, ...]] = ("slot", "basis", "outcome", "basis_catalog", "synthetic")

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        set_(self, "slot", _frozen(self.slot, np.int64))
        set_(self, "basis", _frozen(self.basis, np.uint8))
        set_(self, "outcome", _frozen(self.outcome, np.int8))
        set_(self, "basis_catalog", tuple(str(b) for b in self.basis_catalog))
        n = self.slot.shape[0]
        if self.slot.ndim != 1 or self.basis.shape != (n,) or self.outcome.shape != (n,):
            raise ValueError("BobView arrays must be 1-d and of equal length")
        if n and not np.all(np.isin(self.outcome, (-1, 1))):
            raise ValueError("Bob's outcomes must be +1 / -1")
        if n and self.basis.max() >= len(self.basis_catalog):
            raise ValueError("basis index outside the catalog")

    def __len__(self) -> int:
        return int(self.slot.shape[0])

    def to_arrays(self) -> dict[str, np.ndarray]:
        return {"slot": self.slot, "basis": self.basis, "outcome": self.outcome,
                "basis_catalog": np.array(self.basis_catalog), "synthetic": np.array(self.synthetic)}


def require_view(obj) -> BobView:
    if type(obj) is not BobView:
        raise LeakageError(f"Bob's decoders accept only BobView, got {type(obj).__name__}")
    return obj


@dataclass(frozen=True, eq=False)
class Protocol:
    """Agreed in advance and known to both parties: keys, series length, Bob's basis catalog.

    Frames of L = key length slots start at slot 0 (pre-agreed clock); no signal marks them.
    """

    keys: BinaryKeys
    n_slots: int
    bob_bases: tuple[str, ...] = ("X", "Y", "Z")

    def __post_init__(self) -> None:
        object.__setattr__(self, "bob_bases", tuple(self.bob_bases))
        if int(self.n_slots) < self.keys.length or int(self.n_slots) % self.keys.length:
            raise ValueError("n_slots must be a positive multiple of the key length")

    @property
    def frame_length(self) -> int:
        return self.keys.length

    @property
    def n_frames(self) -> int:
        return int(self.n_slots) // self.keys.length

    def chip_of(self, symbol: int, slots: np.ndarray) -> np.ndarray:
        return self.keys.chips(symbol)[np.asarray(slots) % self.keys.length]
