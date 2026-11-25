"""Cutting Bob's record into windows.

Window k = the events with event_index in [k W, (k+1) W). The boundaries are public protocol
knowledge (like a shared clock); no hidden label is used. Only complete windows are kept.
Bases are mapped BY NAME onto the encoder's basis catalog, so the index order in a file can
never change the encoding.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..data.schemas import BobObservation
from .base import require_bob_observation


@dataclass(frozen=True, eq=False)
class WindowArrays:
    window_ids: np.ndarray   # (n,)    int64
    basis: np.ndarray        # (n, W)  int64 index into the ENCODER's basis catalog
    outcome: np.ndarray      # (n, W)  int8: 0 / 1 / -1 (no click)

    @property
    def n_windows(self) -> int:
        return int(self.basis.shape[0])

    @property
    def window_size(self) -> int:
        return int(self.basis.shape[1])

    def slice(self, start: int, stop: int) -> "WindowArrays":
        return WindowArrays(self.window_ids[start:stop], self.basis[start:stop], self.outcome[start:stop])


def catalog_map(bob_catalog: Sequence[str], encoder_catalog: Sequence[str]) -> np.ndarray:
    """Index map from the observation's basis catalog to the encoder's catalog."""
    lookup = {name: i for i, name in enumerate(encoder_catalog)}
    missing = [name for name in bob_catalog if name not in lookup]
    if missing:
        raise ValueError(f"Bob bases {missing} are not in the encoder catalog {tuple(encoder_catalog)}")
    return np.array([lookup[name] for name in bob_catalog], dtype=np.int64)


def window_arrays_from_observation(bob: BobObservation, window_size: int, catalog: Sequence[str]) -> WindowArrays:
    """All complete windows of one observation record (vectorised)."""
    require_bob_observation(bob)
    w = int(window_size)
    ei = bob.event_index
    if np.unique(ei).size != ei.size:
        raise ValueError("event_index contains duplicates")
    mapped = catalog_map(bob.basis_catalog, catalog)[bob.basis.astype(np.intp)]
    wid = ei // w
    pos = (ei % w).astype(np.intp)
    ids, inverse, counts = np.unique(wid, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    basis = np.full((ids.size, w), -1, dtype=np.int64)
    outcome = np.zeros((ids.size, w), dtype=np.int8)
    basis[inverse, pos] = mapped
    outcome[inverse, pos] = bob.outcome
    complete = (counts == w) & np.all(basis >= 0, axis=1)
    return WindowArrays(ids[complete].astype(np.int64), basis[complete], outcome[complete])


def split_windows(bob: BobObservation, window_size: int) -> list[BobObservation]:
    """Complete windows as separate BobObservation objects (convenience / tests)."""
    require_bob_observation(bob)
    w = int(window_size)
    out = []
    for k in np.unique(bob.event_index // w):
        idx = np.flatnonzero(bob.event_index // w == k)
        window = bob.select(idx)
        if len(window) == w and np.array_equal(window.event_index, k * w + np.arange(w)):
            out.append(window)
    return out


def stack_windows(windows: Sequence[BobObservation], window_size: int, catalog: Sequence[str]) -> WindowArrays:
    """Stack explicitly given windows; each must be one complete protocol window."""
    w = int(window_size)
    ids, bases, outcomes = [], [], []
    for window in windows:
        require_bob_observation(window)
        ei = window.event_index
        if len(window) != w or ei[0] % w != 0 or not np.array_equal(ei, ei[0] + np.arange(w)):
            raise ValueError("each window must contain exactly the events k*W ... k*W + W - 1")
        ids.append(int(ei[0]) // w)
        bases.append(catalog_map(window.basis_catalog, catalog)[window.basis.astype(np.intp)])
        outcomes.append(window.outcome)
    if not windows:
        return WindowArrays(np.zeros(0, np.int64), np.zeros((0, w), np.int64), np.zeros((0, w), np.int8))
    return WindowArrays(np.array(ids, dtype=np.int64), np.stack(bases), np.stack(outcomes).astype(np.int8))
