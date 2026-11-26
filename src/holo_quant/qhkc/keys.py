"""Binary keys K0 / K1 of QHKC: fixed, reproducible, independent +-1 chip sequences.

A key is derived from (KEY_DOMAIN, key_seed, name) through SHA-256 -> its own PCG64 generator.
Keys never touch the simulation streams (``RngStreams``): the physical randomness of a run cannot
be recomputed from the keys and the keys cannot be recomputed from the run. Bob knows K0 and K1
(agreed in advance); he never learns which one Alice applies.

Keys are balanced (as many +1 as -1 chips) by default, so a constant bias of Bob's outcomes
(e.g. a partially entangled source) contributes nothing to the matched-filter scores.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

KEY_DOMAIN = "holo_quant/qhkc/binary-key/v1"


def _generator(key_seed: int, name: str) -> np.random.Generator:
    digest = hashlib.sha256(f"{KEY_DOMAIN}|{int(key_seed)}|{name}".encode("utf-8")).digest()
    return np.random.Generator(np.random.PCG64(int.from_bytes(digest[:16], "big")))


def chip_sequence(key_seed: int, name: str, length: int, balanced: bool = True) -> np.ndarray:
    """+-1 chips (int8, read-only) fully determined by (key_seed, name, length)."""
    length = int(length)
    if length < 2 or (balanced and length % 2):
        raise ValueError("a key needs length >= 2 (even when balanced)")
    g = _generator(key_seed, name)
    chips = g.permutation(np.repeat(np.array([1, -1]), length // 2)) if balanced else g.choice([-1, 1], length)
    out = np.asarray(chips, dtype=np.int8)
    out.setflags(write=False)
    return out


@dataclass(frozen=True, eq=False)
class BinaryKeys:
    """K0 (symbol 0) and K1 (symbol 1), equal length L."""

    k0: np.ndarray
    k1: np.ndarray
    key_seed: int
    names: tuple[str, str] = ("K0", "K1")

    def __post_init__(self) -> None:
        for attr in ("k0", "k1"):
            a = np.array(getattr(self, attr), dtype=np.int8, copy=True)
            if a.ndim != 1 or a.size < 2 or not np.all(np.isin(a, (-1, 1))):
                raise ValueError(f"{attr} must be a 1-d sequence of +-1 chips")
            a.setflags(write=False)
            object.__setattr__(self, attr, a)
        if self.k0.shape != self.k1.shape:
            raise ValueError("K0 and K1 must have the same length")
        if np.array_equal(self.k0, self.k1) or np.array_equal(self.k0, -self.k1):
            raise ValueError("K0 and K1 must differ (and not be each other's negation)")

    @property
    def length(self) -> int:
        return int(self.k0.size)

    def chips(self, symbol: int) -> np.ndarray:
        if symbol not in (0, 1):
            raise ValueError("binary scheme: symbol must be 0 or 1")
        return self.k0 if symbol == 0 else self.k1

    def cross_correlation(self) -> float:
        return float(np.mean(self.k0.astype(float) * self.k1))

    def fingerprint(self) -> str:
        return hashlib.sha256(self.k0.tobytes() + b"|" + self.k1.tobytes()).hexdigest()

    def describe(self) -> dict:
        return {"key_seed": int(self.key_seed), "names": list(self.names), "length": self.length,
                "balance": [int(self.k0.sum()), int(self.k1.sum())], "cross_correlation": self.cross_correlation(),
                "sha256": self.fingerprint(), "domain": KEY_DOMAIN}


def make_keys(key_seed: int, length: int, *, max_cross: float | None = None, balanced: bool = True,
              prefix: str = "K") -> BinaryKeys:
    """K0 = chips(prefix0); K1 = chips(prefix1), re-derived as prefix1#1, #2, ... (deterministic, no
    data involved) until |<K0, K1>| / L <= max_cross (default 2 / sqrt(L)). The used name is recorded."""
    limit = 2.0 / np.sqrt(length) if max_cross is None else float(max_cross)
    k0 = chip_sequence(key_seed, f"{prefix}0", length, balanced)
    for attempt in range(1000):
        name1 = f"{prefix}1" if attempt == 0 else f"{prefix}1#{attempt}"
        k1 = chip_sequence(key_seed, name1, length, balanced)
        if abs(float(np.mean(k0.astype(float) * k1))) <= limit:
            return BinaryKeys(k0, k1, int(key_seed), (f"{prefix}0", name1))
    raise RuntimeError("no key pair within the cross-correlation limit")   # pragma: no cover
