"""Bob's local decoders. Input: ``BobView`` (his own record) and ``Protocol`` (agreed keys) ONLY.

This module imports nothing from the simulator, Alice's operations or the controls (checked by
``leakage.audit_imports``); every public function calls ``require_view`` on its input.

Matched filter (the binary-key concept): S_k = (1/N) sum_i b_i K_k(i), Delta S = S_1 - S_0, over
all of Bob's events or per basis. Alternatives: a sign-free energy statistic, the key-free
marginal mean (classical control), a supervised ridge-logistic baseline and a supervised HoloCube
decoder on a key-free chip-position profile (both trained with labels on separate training series:
an analyst upper bound, not part of the protocol), CUSUM onset / offset detection and per-frame
sequence decoding.
"""
from __future__ import annotations

import hashlib
from typing import Sequence

import numpy as np

from ..config import HolographicConfig
from ..holographic.pair import CubePair
from .view import BobView, Protocol, require_view


def _b(view: BobView) -> np.ndarray:
    return require_view(view).outcome.astype(float)


def chip_products(view: BobView, protocol: Protocol, symbol: int) -> np.ndarray:
    """z_i = b_i K_symbol(i) for every event of Bob."""
    return _b(view) * protocol.chip_of(symbol, view.slot)


def series_features(view: BobView, protocol: Protocol) -> dict[str, float]:
    b = _b(view)
    out = {"mf_delta": float(np.mean(chip_products(view, protocol, 1) - chip_products(view, protocol, 0))),
           "marginal_mean": float(b.mean())}
    energy = presence = 0.0
    for i, name in enumerate(view.basis_catalog):
        m = view.basis == i
        n = int(m.sum())
        s0 = float(chip_products(view, protocol, 0)[m].mean()) if n else 0.0
        s1 = float(chip_products(view, protocol, 1)[m].mean()) if n else 0.0
        out[f"S0[{name}]"], out[f"S1[{name}]"] = s0, s1
        out[f"mf_delta[{name}]"] = s1 - s0
        out[f"marginal[{name}]"] = float(b[m].mean()) if n else 0.0
        energy += n * (s1 ** 2 - s0 ** 2)
        presence += n * (s1 ** 2 + s0 ** 2)
    out["mf_energy"], out["mf_presence"] = energy, presence
    return out


DIRECT_SCORES = ("mf_delta", "mf_energy", "mf_presence", "marginal_mean")


def score_series(views: Sequence[BobView], protocol: Protocol) -> dict[str, np.ndarray]:
    """Unsupervised series scores (no training): keyed matched filters and the key-free marginal."""
    feats = [series_features(v, protocol) for v in views]
    names = list(DIRECT_SCORES) + [k for k in feats[0] if k.startswith("mf_delta[")]
    return {k: np.array([f[k] for f in feats]) for k in names}


def feature_matrix(views: Sequence[BobView], protocol: Protocol) -> np.ndarray:
    feats = [series_features(v, protocol) for v in views]
    keys = [k for k in feats[0] if k.startswith(("S0[", "S1[", "marginal["))]
    return np.array([[f[k] for k in keys] for f in feats])


class RidgeLogistic:
    """Supervised baseline on the per-basis matched-filter and marginal features (IRLS, ridge 1.0)."""

    name = "logistic"

    def __init__(self, ridge: float = 1.0, max_iter: int = 50) -> None:
        self.ridge, self.max_iter = float(ridge), int(max_iter)

    def fit(self, x: np.ndarray, y) -> "RidgeLogistic":
        y = np.asarray(y, dtype=float)
        self.mu, self.sd = x.mean(axis=0), x.std(axis=0) + 1e-12
        z = np.column_stack([np.ones(len(x)), (x - self.mu) / self.sd])
        w = np.zeros(z.shape[1])
        reg = self.ridge * np.eye(z.shape[1])
        reg[0, 0] = 0.0
        for _ in range(self.max_iter):
            p = 1.0 / (1.0 + np.exp(-z @ w))
            h = z.T @ (z * (p * (1 - p))[:, None]) + reg
            step = np.linalg.solve(h, z.T @ (y - p) - reg @ w)
            w += step
            if np.max(np.abs(step)) < 1e-10:
                break
        self.w = w
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        return np.column_stack([np.ones(len(x)), (x - self.mu) / self.sd]) @ self.w


def chip_profile(view: BobView, protocol: Protocol) -> np.ndarray:
    """Key-free profile: mean outcome per (basis, position within the frame), averaged over frames."""
    b = _b(view)
    nb, L = len(view.basis_catalog), protocol.frame_length
    cell = view.basis.astype(int) * L + (view.slot % L)
    s = np.bincount(cell, weights=b, minlength=nb * L)
    n = np.bincount(cell, minlength=nb * L)
    return np.where(n > 0, s / np.maximum(n, 1), 0.0)


class HoloCubeDecoder:
    """Supervised HoloCube (CubePair, FHRR) on a phase-encoded chip profile; score = R1 - R0.

    Encoding: v = exp(i * scale * W g / sqrt(len g)), W ~ N(0, 1) fixed (own codebook seed), so the
    phase of every component has an O(1) spread and nearby profiles give correlated hypervectors."""

    name = "holocube"

    def __init__(self, dimension: int = 2048, codebook_seed: int = 11, scale: float = 2.0) -> None:
        self.dimension, self.codebook_seed, self.scale = int(dimension), int(codebook_seed), float(scale)
        self._w = None

    def _encode(self, profiles: np.ndarray) -> np.ndarray:
        if self._w is None or self._w.shape[1] != profiles.shape[1]:
            seed = int.from_bytes(hashlib.sha256(f"qhkc-holocube|{self.codebook_seed}".encode()).digest()[:8], "big")
            self._w = np.random.default_rng(seed).standard_normal((self.dimension, profiles.shape[1]))
        phases = self.scale * profiles @ self._w.T / np.sqrt(profiles.shape[1])
        return np.exp(1j * phases).astype(np.complex64)

    def fit(self, profiles: np.ndarray, y) -> "HoloCubeDecoder":
        y = np.asarray(y)
        v = self._encode(profiles)
        self.pair = CubePair(HolographicConfig(dimension=self.dimension, backend="fhrr")).fit(v[y == 0], v[y == 1])
        return self

    def score(self, profiles: np.ndarray) -> np.ndarray:
        return -self.pair.delta(self._encode(profiles), "correlation")


# --------------------------------------------------------------------------- time structure
def cusum(z: np.ndarray, eps: float) -> np.ndarray:
    """One-sided CUSUM g_t = max(0, g_{t-1} + log(1 + eps z_t)) for z = +-1 (vectorised)."""
    s = np.cumsum(np.log1p(eps * np.asarray(z, dtype=float)))
    return s - np.minimum(np.minimum.accumulate(s), 0.0)


def onset_statistic(view: BobView, protocol: Protocol, eps: float) -> dict:
    """CUSUM for K0 and K1; the alarm statistic is max over both keys and all slots."""
    g = np.stack([cusum(chip_products(view, protocol, s), eps) for s in (0, 1)])
    return {"max": float(g.max()), "g": g}


def detect_onset(view: BobView, protocol: Protocol, eps: float, threshold: float) -> dict:
    """First alarm (max_s g_s > threshold), its key, the onset estimate (last zero of g before the alarm)
    and the offset estimate (same CUSUM run backwards in time from the end of the series)."""
    g = onset_statistic(view, protocol, eps)["g"]
    over = np.nonzero(g.max(axis=0) > threshold)[0]
    if over.size == 0:
        return {"alarm": None, "symbol": None, "onset": None, "offset": None}
    t = int(over[0])
    s = int(np.argmax(g[:, t]))
    zeros = np.nonzero(g[s, :t] == 0.0)[0]
    onset = int(zeros[-1] + 1) if zeros.size else 0
    back = cusum(chip_products(view, protocol, s)[::-1], eps)
    over_b = np.nonzero(back > threshold)[0]
    offset = None
    if over_b.size:
        zb = np.nonzero(back[: over_b[0]] == 0.0)[0]
        offset = int(len(back) - (zb[-1] + 1 if zb.size else 0))
    return {"alarm": t, "symbol": s, "onset": onset, "offset": offset}


def decode_frames(view: BobView, protocol: Protocol) -> tuple[np.ndarray, np.ndarray]:
    """Per frame Delta S_f = S_1 - S_0 and the decoded symbol (1 if Delta S_f > 0, else 0)."""
    frame = require_view(view).slot // protocol.frame_length
    d = chip_products(view, protocol, 1) - chip_products(view, protocol, 0)
    sums = np.bincount(frame, weights=d, minlength=protocol.n_frames)
    counts = np.bincount(frame, minlength=protocol.n_frames)
    ds = sums / np.maximum(counts, 1)
    return ds, (ds > 0).astype(np.int8)


def transitions(symbols: np.ndarray) -> np.ndarray:
    s = np.asarray(symbols)
    return np.nonzero(s[1:] != s[:-1])[0] + 1
