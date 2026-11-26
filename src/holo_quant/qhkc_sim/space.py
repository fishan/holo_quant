"""Named tensor-product Hilbert spaces H = H_1 (x) H_2 (x) ... (x) H_n.

The order of the subsystems is the order of the tensor product; the first factor is the most
significant index (as in v1: |ab> with a = Alice). Every state, operator and channel of qhkc_sim
states on which named subsystems it acts.
"""
from __future__ import annotations

from math import prod
from typing import Iterable, Sequence

import numpy as np


def as_names(on: str | Iterable[str]) -> tuple[str, ...]:
    """'A' -> ('A',); ('A', 'B') -> ('A', 'B')."""
    if isinstance(on, str):
        return (on,)
    names = tuple(str(n) for n in on)
    if not names:
        raise ValueError("at least one subsystem name is required")
    return names


class Space:
    """Ordered named subsystems with their dimensions, e.g. Space([("A", 2), ("B", 2), ("M", 3)])."""

    __slots__ = ("_names", "_dims")

    def __init__(self, subsystems: Iterable[tuple[str, int]]) -> None:
        names, dims = [], []
        for name, d in subsystems:
            name, d = str(name), int(d)
            if not name:
                raise ValueError("subsystem names must be non-empty")
            if d < 1:
                raise ValueError(f"subsystem {name!r}: dimension must be >= 1, got {d}")
            if name in names:
                raise ValueError(f"duplicate subsystem name {name!r}")
            names.append(name)
            dims.append(d)
        if not names:
            raise ValueError("a space needs at least one subsystem")
        self._names, self._dims = tuple(names), tuple(dims)

    @classmethod
    def qubits(cls, *names: str) -> "Space":
        return cls((n, 2) for n in names)

    @property
    def names(self) -> tuple[str, ...]:
        return self._names

    @property
    def dims(self) -> tuple[int, ...]:
        return self._dims

    @property
    def items(self) -> tuple[tuple[str, int], ...]:
        return tuple(zip(self._names, self._dims))

    @property
    def dim(self) -> int:
        return prod(self._dims)

    @property
    def n(self) -> int:
        return len(self._names)

    def index(self, name: str) -> int:
        try:
            return self._names.index(name)
        except ValueError:
            raise KeyError(f"no subsystem {name!r} in {self}") from None

    def axes(self, on: str | Iterable[str]) -> tuple[int, ...]:
        names = as_names(on)
        if len(set(names)) != len(names):
            raise ValueError(f"repeated subsystem in {names}")
        return tuple(self.index(n) for n in names)

    def dims_of(self, on: str | Iterable[str]) -> tuple[int, ...]:
        return tuple(self._dims[i] for i in self.axes(on))

    def keep(self, on: str | Iterable[str]) -> "Space":
        """Subspace of the named subsystems, in the order given."""
        names = as_names(on)
        return Space((n, self._dims[self.index(n)]) for n in names)

    def without(self, on: str | Iterable[str]) -> "Space":
        drop = set(as_names(on))
        for n in drop:
            self.index(n)
        return Space((n, d) for n, d in self.items if n not in drop)

    def replace(self, name: str, dim: int) -> "Space":
        i = self.index(name)
        return Space((n, dim if j == i else d) for j, (n, d) in enumerate(self.items))

    def rename(self, mapping: dict[str, str]) -> "Space":
        return Space((mapping.get(n, n), d) for n, d in self.items)

    def __add__(self, other: "Space") -> "Space":
        return Space(self.items + other.items)

    def __contains__(self, name: object) -> bool:
        return name in self._names

    def __len__(self) -> int:
        return len(self._names)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Space) and self.items == other.items

    def __hash__(self) -> int:
        return hash(self.items)

    def __repr__(self) -> str:
        return "Space(" + ", ".join(f"{n}:{d}" for n, d in self.items) + ")"


def check_operator(op, dims: Sequence[int], what: str = "operator", square: bool = True) -> None:
    d = prod(dims)
    shape = np.shape(op)
    if square and shape != (d, d):
        raise ValueError(f"{what}: expected shape ({d}, {d}) for subsystem dims {tuple(dims)}, got {shape}")
