"""Named, independent, reproducible random streams.

Every random process gets its own stream derived from (seed, namespace path, stream name)
through ``numpy.random.SeedSequence``. This matters for leakage hygiene, not only for
reproducibility: if Alice and Bob drew from ONE generator, the number of draws consumed by
Alice's actions would shift Bob's random sequence, making Bob's raw data a deterministic
function of Alice's choices for a fixed seed. With separate streams Bob's randomness is
untouched by anything Alice does.
"""
from __future__ import annotations

import hashlib

import numpy as np

# Canonical stream names. Owners in brackets.
STANDARD_STREAMS: tuple[str, ...] = (
    "alice_choice",    # [schedule] Alice's choice of operation / basis
    "alice_meas",      # [Alice] Born-rule sampling of her outcome
    "detector_A",      # [Alice] readout errors
    "loss_A",          # [Alice] detector losses
    "noise_A",         # [channel to Alice] per-pair random noise
    "bob_basis",       # [schedule] Bob's independent basis choice
    "bob_meas",        # [Bob] Born-rule sampling of his outcome
    "detector_B",      # [Bob] readout errors
    "loss_B",          # [Bob] detector losses
    "noise_B",         # [channel to Bob] per-pair random noise
    "hidden_lambda",   # [classical LHV source] shared hidden variable
    "synthetic_leak",  # [positive control only] deliberately signalling source
    "codebook",        # [stage 2/3] random holographic keys
    "split",           # [analysis] train/test assignment
    "permutation",     # [analysis] permutation tests
)


def _name_key(name: str) -> int:
    if not isinstance(name, str) or not name:
        raise ValueError(f"stream name must be a non-empty string, got {name!r}")
    return int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:8], "little")


class RngStreams:
    """Factory of independent ``numpy.random.Generator`` objects addressed by name.

    ``get(name)`` returns the same (stateful) generator for repeated calls on one instance;
    a new ``RngStreams`` with the same seed and path reproduces every stream from scratch.
    """

    def __init__(self, seed: int, path: tuple[str, ...] = ()) -> None:
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or int(seed) < 0:
            raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
        self._seed = int(seed)
        self._path = tuple(path)
        for part in self._path:
            _name_key(part)
        self._cache: dict[str, np.random.Generator] = {}

    @property
    def seed(self) -> int:
        return self._seed

    @property
    def path(self) -> tuple[str, ...]:
        return self._path

    def seed_sequence(self, name: str) -> np.random.SeedSequence:
        key = tuple(_name_key(part) for part in (*self._path, name))
        return np.random.SeedSequence(entropy=self._seed, spawn_key=key)

    def get(self, name: str) -> np.random.Generator:
        if name not in self._cache:
            self._cache[name] = self.fresh(name)
        return self._cache[name]

    def fresh(self, name: str) -> np.random.Generator:
        """A new generator positioned at the start of the stream (not cached)."""
        return np.random.Generator(np.random.PCG64(self.seed_sequence(name)))

    def child(self, name: str) -> "RngStreams":
        """Independent namespace, e.g. one per experimental series (train/test/hold-out)."""
        return RngStreams(self._seed, (*self._path, name))

    def used_streams(self) -> tuple[str, ...]:
        return tuple(sorted(self._cache))

    def describe(self) -> dict:
        return {"seed": self._seed, "path": list(self._path), "used_streams": list(self.used_streams())}

    def __repr__(self) -> str:
        return f"RngStreams(seed={self._seed}, path={self._path!r})"
