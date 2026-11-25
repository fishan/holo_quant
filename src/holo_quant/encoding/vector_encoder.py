"""QuantumVectorEncoder: a window of Bob's observations -> one 16384-dim complex vector.

Notation for one window of W events: b_t = Bob's basis, o_t = outcome (0 / 1 / -1 no click),
d_t = detected, s_t = 1 - 2 o_t for detected events (0 otherwise), B = number of Bob's bases.

Blocks (see ``holo_quant.config.ENCODING_BLOCKS``) and their roles:

* raw        one-hot of (b_t, o_t) at every position — the complete record;
* centered   x_b[t] = s_t - mean_b for events in basis b (per-basis channels, length W each);
             the window's bias is removed, only the temporal structure is left;
* stats      z_b = sum_{t in b} s_t / sqrt(n_b), z_all, sign autocorrelations at lags 1..L
             (each ~ N(0, 1) for fair independent outcomes), runs-test z, no-click fractions;
* basis_hist counts of (b, o) / W;
* spectrum   A_k = |rfft(x_b)|  (temporal periodicities of the centred channels);
* phase      exp(i phi_k) of the same coefficients, 0 where A_k = 0; spectrum * phase = H_k;
* hrr_seq    holographic sequence code (invertible by probing for W << D);
* hrr_bag    holographic code of the per-basis sign sums and losses.

Scaling (``block_norm="fixed"``) uses data-independent constants chosen so that every block has
expected squared norm ~1 for fair independent outcomes; the encoder is therefore linear in the
sign/one-hot data inside the raw, centered and HRR blocks. ``normalize`` divides the whole vector
by sqrt(number of blocks). The encoder is a pure, deterministic function of (window, config).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..config import EncoderConfig, config_hash
from ..data.schemas import NO_CLICK, BobObservation
from ..rng import RngStreams
from .base import EncodedBatch
from .fft_encoder import FFTEncoder
from .hrr_encoder import HRRCodebook, bag_vectors, sequence_vectors
from .layout import BlockLayout, n_statistics
from .phase_encoder import PhaseEncoder
from .windows import WindowArrays, stack_windows, window_arrays_from_observation


def runs_z(signs: np.ndarray) -> float:
    """Wald-Wolfowitz runs test z-score of a +-1 sequence (zeros = missing, skipped)."""
    v = signs[signs != 0]
    n = v.size
    n_pos = int((v > 0).sum())
    n_neg = n - n_pos
    if n < 2 or n_pos == 0 or n_neg == 0:
        return 0.0
    runs = 1 + int(np.count_nonzero(v[1:] != v[:-1]))
    mu = 2.0 * n_pos * n_neg / n + 1.0
    var = 2.0 * n_pos * n_neg * (2.0 * n_pos * n_neg - n) / (n**2 * (n - 1.0))
    return float((runs - mu) / np.sqrt(var)) if var > 0 else 0.0


class QuantumVectorEncoder:
    def __init__(self, config: EncoderConfig | None = None) -> None:
        self.config = cfg = config or EncoderConfig()
        self.layout = BlockLayout.from_config(cfg)
        self.dimension = cfg.dimension
        self.window_size = cfg.window_size
        self.catalog = tuple(cfg.bob_bases)
        self.n_bases = len(self.catalog)
        self.n_freq = cfg.window_size // 2 + 1
        self.encoder_hash = config_hash(cfg)
        self.fft = FFTEncoder(norm="ortho")
        self.phase_encoder = PhaseEncoder()
        streams = RngStreams(cfg.codebook_seed).child("encoding")
        self.seq_codebook = (
            HRRCodebook.generate(streams.child("hrr_seq").get("codebook"), self.n_bases, self.layout.size("hrr_seq"))
            if self.layout.has("hrr_seq") else None
        )
        self.bag_codebook = (
            HRRCodebook.generate(streams.child("hrr_bag").get("codebook"), self.n_bases, self.layout.size("hrr_bag"))
            if self.layout.has("hrr_bag") else None
        )
        b = self.catalog
        self.stat_names = (
            tuple(f"z[{x}]" for x in b) + ("z_all",)
            + tuple(f"autocorr[{k}]" for k in range(1, cfg.autocorr_lags + 1))
            + ("runs_z",) + tuple(f"no_click_frac[{x}]" for x in b)
        )
        assert len(self.stat_names) == n_statistics(self.n_bases, cfg.autocorr_lags)
        self.hist_names = tuple(f"p[{x},{c}]" for x in b for c in ("0", "1", "no_click"))
        self.scales = self._fixed_scales()

    # ------------------------------------------------------------------ helpers
    def _fixed_scales(self) -> dict[str, float]:
        w, b, k = self.window_size, self.n_bases, self.n_freq
        scales = {
            "raw": 1.0 / np.sqrt(w),
            "centered": 1.0 / np.sqrt(w),
            "stats": 1.0 / np.sqrt(len(self.stat_names)),
            "basis_hist": np.sqrt(2.0 * b),
            "spectrum": np.sqrt(2.0 / w),
            "phase": 1.0 / np.sqrt(b * k),
        }
        if self.seq_codebook is not None:
            scales["hrr_seq"] = 1.0 / np.sqrt(self.seq_codebook.dim * w)
        if self.bag_codebook is not None:
            scales["hrr_bag"] = 1.0 / np.sqrt(self.bag_codebook.dim * w)
        return scales

    def _signals(self, wa: WindowArrays):
        o = wa.outcome
        det = o >= 0
        s = np.where(det, 1.0 - 2.0 * o, 0.0)
        nc = o == NO_CLICK
        onehot = wa.basis[:, None, :] == np.arange(self.n_bases)[None, :, None]  # (n, B, W)
        return s, det, nc, onehot

    # ------------------------------------------------------------------ individual representations
    def encode_raw(self, wa: WindowArrays) -> np.ndarray:
        n, w = wa.basis.shape
        cat = np.where(wa.outcome == NO_CLICK, 2, wa.outcome).astype(np.intp)
        channel = wa.basis.astype(np.intp) * 3 + cat
        raw = np.zeros((n, 3 * self.n_bases, w))
        raw[np.arange(n)[:, None], channel, np.arange(w)[None, :]] = 1.0
        return raw.reshape(n, -1)

    def encode_centered(self, wa: WindowArrays) -> np.ndarray:
        """(n, B, W) centred per-basis sign channels."""
        s, det, _, onehot = self._signals(wa)
        mask = onehot & det[:, None, :]
        n_b = mask.sum(axis=-1)
        mean_b = (mask * s[:, None, :]).sum(axis=-1) / np.maximum(n_b, 1)
        return mask * (s[:, None, :] - mean_b[:, :, None])

    def encode_statistics(self, wa: WindowArrays) -> np.ndarray:
        s, det, nc, onehot = self._signals(wa)
        n, w = s.shape
        mask = onehot & det[:, None, :]
        n_b = mask.sum(axis=-1)
        z_b = (mask * s[:, None, :]).sum(axis=-1) / np.sqrt(np.maximum(n_b, 1))
        n_det = det.sum(axis=-1)
        z_all = s.sum(axis=-1) / np.sqrt(np.maximum(n_det, 1))
        lags = self.config.autocorr_lags
        auto = np.stack([(s[:, :-k] * s[:, k:]).sum(axis=-1) / np.sqrt(w - k) for k in range(1, lags + 1)], axis=-1) \
            if lags else np.zeros((n, 0))
        runs = np.array([runs_z(row) for row in s])
        nc_frac = (onehot & nc[:, None, :]).sum(axis=-1) / np.maximum(onehot.sum(axis=-1), 1)
        return np.concatenate([z_b, z_all[:, None], auto, runs[:, None], nc_frac], axis=-1)

    def encode_basis_hist(self, wa: WindowArrays) -> np.ndarray:
        n, w = wa.basis.shape
        cat = np.where(wa.outcome == NO_CLICK, 2, wa.outcome).astype(np.intp)
        counts = np.zeros((n, self.n_bases, 3))
        np.add.at(counts, (np.repeat(np.arange(n), w), wa.basis.reshape(-1).astype(np.intp), cat.reshape(-1)), 1.0)
        return counts.reshape(n, -1) / w

    def encode_spectrum(self, wa: WindowArrays) -> tuple[np.ndarray, np.ndarray]:
        """(A_k, exp(i phi_k)) of the centred channels, each (n, B, W // 2 + 1)."""
        spectrum = self.fft.transform(self.encode_centered(wa))
        amplitude = self.fft.magnitude(spectrum)
        return amplitude, self.phase_encoder.encode(self.fft.phase(spectrum), amplitude)

    def encode_hrr_sequence(self, wa: WindowArrays) -> np.ndarray:
        return sequence_vectors(wa.basis, wa.outcome, self.seq_codebook)

    def encode_hrr_bag(self, wa: WindowArrays) -> np.ndarray:
        return bag_vectors(wa.basis, wa.outcome, self.bag_codebook)

    def feature_blocks(self, wa: WindowArrays) -> dict[str, np.ndarray]:
        """Unscaled content of every enabled block, flattened to (n, block size)."""
        n = wa.n_windows
        out: dict[str, np.ndarray] = {}
        names = set(self.layout.content_blocks)
        if "raw" in names:
            out["raw"] = self.encode_raw(wa)
        if "centered" in names:
            out["centered"] = self.encode_centered(wa).reshape(n, -1)
        if "stats" in names:
            out["stats"] = self.encode_statistics(wa)
        if "basis_hist" in names:
            out["basis_hist"] = self.encode_basis_hist(wa)
        if "spectrum" in names or "phase" in names:
            amplitude, phasor = self.encode_spectrum(wa)
            if "spectrum" in names:
                out["spectrum"] = amplitude.reshape(n, -1)
            if "phase" in names:
                out["phase"] = phasor.reshape(n, -1)
        if "hrr_seq" in names:
            out["hrr_seq"] = self.encode_hrr_sequence(wa)
        if "hrr_bag" in names:
            out["hrr_bag"] = self.encode_hrr_bag(wa)
        return out

    def _scale(self, name: str, values: np.ndarray) -> np.ndarray:
        if self.config.block_norm == "fixed":
            return values * self.scales[name]
        norm = np.linalg.norm(values, axis=-1, keepdims=True)
        return np.where(norm > 0, values / np.where(norm > 0, norm, 1.0), 0.0)

    # ------------------------------------------------------------------ public API
    def encode_arrays(self, wa: WindowArrays) -> EncodedBatch:
        if wa.window_size != self.window_size:
            raise ValueError(f"windows have size {wa.window_size}, encoder expects {self.window_size}")
        n = wa.n_windows
        out = np.zeros((n, self.dimension), dtype=self.config.dtype)
        step = self.config.chunk_windows
        for start in range(0, n, step):
            sub = wa.slice(start, start + step)
            for name, values in self.feature_blocks(sub).items():
                out[start:start + sub.n_windows, self.layout.slices[name]] = self._scale(name, values)
        if self.config.normalize:
            out /= np.sqrt(len(self.layout.content_blocks))
        return EncodedBatch(out, wa.window_ids, self.encoder_hash, dict(self.layout.slices))

    def encode(self, windows: Sequence[BobObservation]) -> EncodedBatch:
        return self.encode_arrays(stack_windows(windows, self.window_size, self.catalog))

    encode_batch = encode

    def encode_observation(self, bob: BobObservation) -> EncodedBatch:
        """Encode every complete window of a whole observation record."""
        return self.encode_arrays(window_arrays_from_observation(bob, self.window_size, self.catalog))

    def describe(self) -> dict:
        return {
            "encoder_hash": self.encoder_hash,
            "config": self.config,
            "layout": self.layout.describe(),
            "stat_names": list(self.stat_names),
            "basis_hist_names": list(self.hist_names),
            "fixed_scales": self.scales,
        }
