"""Stage 2 contract: Bob's observations -> 16384-dimensional (complex) vectors.

An encoder is a PURE function of ``BobObservation`` windows. It never receives ``GroundTruth``,
``Diagnostics`` or anything derived from them; ``require_bob_observation`` enforces this at
runtime and ``tests/test_data_separation.py`` checks the imports statically.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Protocol, Sequence, runtime_checkable

import numpy as np

from ..data.schemas import BobObservation, LeakageError

DEFAULT_DIMENSION = 16_384


def require_bob_observation(obj: object) -> BobObservation:
    if not isinstance(obj, BobObservation):
        raise LeakageError(f"encoders accept only BobObservation, got {type(obj).__name__}")
    return obj


@dataclass(frozen=True, eq=False)
class EncodedBatch:
    vectors: np.ndarray                      # (n_windows, dimension), complex
    window_ids: np.ndarray                   # window number = first event_index // window_size (no labels)
    encoder_hash: str                        # hash of the encoder configuration
    blocks: dict[str, slice] = field(default_factory=dict)  # named feature blocks inside a vector

    def __post_init__(self) -> None:
        if self.vectors.ndim != 2:
            raise ValueError("vectors must be a 2-D array (n_windows, dimension)")
        ids = np.array(self.window_ids, dtype=np.int64, copy=True)
        ids.setflags(write=False)
        object.__setattr__(self, "window_ids", ids)
        if ids.shape != (self.vectors.shape[0],):
            raise ValueError("one window id per vector is required")
        for name, sl in self.blocks.items():
            if not (0 <= sl.start <= sl.stop <= self.vectors.shape[1]):
                raise ValueError(f"block {name!r} lies outside the vector")

    def __len__(self) -> int:
        return int(self.vectors.shape[0])

    @property
    def dimension(self) -> int:
        return int(self.vectors.shape[1])

    def block(self, name: str) -> np.ndarray:
        return self.vectors[:, self.blocks[name]]

    def only(self, names: Iterable[str]) -> "EncodedBatch":
        """Copy in which every block except ``names`` is zeroed (ablation studies)."""
        names = set(names)
        unknown = names - set(self.blocks)
        if unknown:
            raise KeyError(f"unknown blocks {sorted(unknown)}")
        out = np.zeros_like(self.vectors)
        for name in names:
            out[:, self.blocks[name]] = self.vectors[:, self.blocks[name]]
        return EncodedBatch(out, self.window_ids, self.encoder_hash, dict(self.blocks))


@runtime_checkable
class WindowEncoder(Protocol):
    dimension: int

    def encode(self, windows: Sequence[BobObservation]) -> EncodedBatch: ...
