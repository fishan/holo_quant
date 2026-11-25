"""Holographic (FHRR) encoding of Bob's windows.

Keys are random unit phasors (Fourier HRR): binding = element-wise product, bundling = sum,
position = cyclic shift (``roll``). Every event t contributes

    s_t * K_{b_t}            (detected, s_t = +1 for outcome 0, -1 for outcome 1)
    1   * L_{b_t}            (no click; L_b = K_b * V_noclick)

``bag`` sums the contributions without positions (it encodes the per-basis sign sums);
``sequence`` shifts the contribution of event t by t positions, so the whole ordered record is
superposed in one vector and can be read back by probing (see ``probe_position``).
The cyclic sum is evaluated as a circular convolution with FFTs.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..data.schemas import NO_CLICK


def random_phasors(rng: np.random.Generator, shape) -> np.ndarray:
    return np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=shape))


@dataclass(frozen=True, eq=False)
class HRRCodebook:
    basis_keys: np.ndarray     # (B, D) unit phasors K_b
    noclick_keys: np.ndarray   # (B, D) L_b = K_b * V_noclick
    _fft_basis: np.ndarray
    _fft_noclick: np.ndarray

    @classmethod
    def generate(cls, rng: np.random.Generator, n_bases: int, dim: int) -> "HRRCodebook":
        k = random_phasors(rng, (n_bases, dim))
        v = random_phasors(rng, dim)
        l = k * v
        for a in (k, l):
            a.setflags(write=False)
        return cls(k, l, np.fft.fft(k, axis=-1), np.fft.fft(l, axis=-1))

    @property
    def dim(self) -> int:
        return int(self.basis_keys.shape[1])

    @property
    def n_bases(self) -> int:
        return int(self.basis_keys.shape[0])


def event_channels(basis: np.ndarray, outcome: np.ndarray, n_bases: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-basis channels (n, B, W): signed detections and no-click indicators."""
    onehot = basis[:, None, :] == np.arange(n_bases)[None, :, None]
    det = outcome >= 0
    signs = np.where(det, 1.0 - 2.0 * outcome, 0.0)
    return onehot * signs[:, None, :], (onehot & (outcome == NO_CLICK)[:, None, :]).astype(float)


def bag_vectors(basis: np.ndarray, outcome: np.ndarray, codebook: HRRCodebook) -> np.ndarray:
    sig, nc = event_channels(basis, outcome, codebook.n_bases)
    return sig.sum(axis=-1) @ codebook.basis_keys + nc.sum(axis=-1) @ codebook.noclick_keys


def sequence_vectors(basis: np.ndarray, outcome: np.ndarray, codebook: HRRCodebook) -> np.ndarray:
    """sum_t roll(s_t K_{b_t} or L_{b_t}, t), computed as an FFT circular convolution."""
    w = basis.shape[1]
    if w > codebook.dim:
        raise ValueError("window longer than the sequence code: positions would wrap around")
    sig, nc = event_channels(basis, outcome, codebook.n_bases)
    spec = np.einsum("nbd,bd->nd", np.fft.fft(sig, n=codebook.dim, axis=-1), codebook._fft_basis)
    if nc.any():
        spec = spec + np.einsum("nbd,bd->nd", np.fft.fft(nc, n=codebook.dim, axis=-1), codebook._fft_noclick)
    return np.fft.ifft(spec, axis=-1)


def sequence_vectors_naive(basis: np.ndarray, outcome: np.ndarray, codebook: HRRCodebook) -> np.ndarray:
    """Reference implementation with explicit rolls (tests only)."""
    n, w = basis.shape
    out = np.zeros((n, codebook.dim), dtype=complex)
    for i in range(n):
        for t in range(w):
            b, o = int(basis[i, t]), int(outcome[i, t])
            key = codebook.noclick_keys[b] if o == NO_CLICK else (1.0 - 2.0 * o) * codebook.basis_keys[b]
            out[i] += np.roll(key, t)
    return out


def probe_position(vectors: np.ndarray, codebook: HRRCodebook, basis_index: int, t: int) -> np.ndarray:
    """Re <v, roll(K_b, t)> / D: about s_t if event t was measured in basis b, else about 0."""
    key = np.roll(codebook.basis_keys[basis_index], t)
    return np.real(vectors @ np.conj(key)) / codebook.dim


def probe_basis(vectors: np.ndarray, codebook: HRRCodebook, basis_index: int) -> np.ndarray:
    """Re <bag, K_b> / D: about the sign sum of basis b."""
    return np.real(vectors @ np.conj(codebook.basis_keys[basis_index])) / codebook.dim
