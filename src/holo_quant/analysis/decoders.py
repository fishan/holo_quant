"""Decoders of Alice's hidden choice from Bob's windows (stage 4).

Every decoder sees only a ``WindowSet``: quantities computed from ``BobObservation`` alone
(encoded vectors, per-window counts and classical summary statistics). Training labels are
passed to ``fit`` explicitly (a calibration sequence that Alice and Bob agreed on in advance);
``score`` never receives labels, so test labels can only enter AFTER the scores are fixed.

Score convention: larger = class 1; every decoder's natural decision threshold is 0.

Decoders:

* ``CubeDecoder``        — the CubePair (two HoloCubes) of stage 3, score = -DeltaR, one score
                           per response metric from a single pass;
* ``CountLLRDecoder``    — log-likelihood ratio of the per-window counts n(basis, outcome) under
                           class-wise multinomials estimated on the training windows. For
                           i.i.d. pairs the counts are sufficient statistics, so this is the
                           (asymptotically) optimal decoder: no decoder of i.i.d. data can beat
                           it (Neyman-Pearson);
* ``FeatureLDADecoder``  — Fisher discriminant on classical summary statistics (marginals,
                           losses, autocorrelations, runs): the classical baseline for SEQUENTIAL
                           structure, which counts cannot see;
* ``CentroidDecoder``    — nearest class mean of the normalised encoded vectors, i.e. the cube
                           without binding. With the exact FHRR backend the cube key cancels and
                           ``cube[fhrr/correlation]`` is mathematically identical to it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np

from ..config import EncoderConfig, HolographicConfig
from ..data.schemas import NO_CLICK, BobObservation
from ..encoding.base import EncodedBatch, require_bob_observation
from ..encoding.vector_encoder import QuantumVectorEncoder, runs_z
from ..encoding.windows import WindowArrays, window_arrays_from_observation
from ..holographic.pair import CubePair
from ..holographic.resonance import RESPONSES

N_LAGS = 8


# --------------------------------------------------------------------------- Bob-side windows
def window_counts(wa: WindowArrays, n_bases: int) -> np.ndarray:
    """(n, B, 3) counts of outcome 0 / 1 / no click per basis in every window."""
    n, w = wa.basis.shape
    cat = np.where(wa.outcome == NO_CLICK, 2, wa.outcome).astype(np.intp)
    counts = np.zeros((n, n_bases, 3))
    np.add.at(counts, (np.repeat(np.arange(n), w), wa.basis.reshape(-1).astype(np.intp), cat.reshape(-1)), 1.0)
    return counts


def window_features(wa: WindowArrays, n_bases: int, lags: int = N_LAGS) -> np.ndarray:
    """Classical summary statistics of every window (computed independently of the encoder).

    Per basis: fraction of outcome 0 among clicks and no-click fraction; overall: normalised
    autocorrelations of the +-1 outcome sequence at lags 1..L and the runs-test z-score.
    """
    counts = window_counts(wa, n_bases)
    det = counts[..., 0] + counts[..., 1]
    tot = counts.sum(axis=-1)
    p0 = np.where(det > 0, counts[..., 0] / np.maximum(det, 1), 0.5)
    nc = np.where(tot > 0, counts[..., 2] / np.maximum(tot, 1), 0.0)
    s = np.where(wa.outcome == NO_CLICK, 0.0, 1.0 - 2.0 * wa.outcome)
    w = s.shape[1]
    auto = np.stack([(s[:, :-k] * s[:, k:]).sum(axis=-1) / np.sqrt(w - k) for k in range(1, lags + 1)], axis=-1)
    runs = np.array([runs_z(row) for row in s])
    return np.concatenate([p0, nc, auto, runs[:, None]], axis=-1)


def feature_names(bases: Sequence[str], lags: int = N_LAGS) -> list[str]:
    return ([f"p0[{b}]" for b in bases] + [f"no_click[{b}]" for b in bases]
            + [f"autocorr[{k}]" for k in range(1, lags + 1)] + ["runs_z"])


@dataclass(frozen=True, eq=False)
class WindowSet:
    """Everything a decoder may know about a set of Bob's windows (no labels)."""

    encoded: EncodedBatch
    counts: np.ndarray       # (n, B, 3)
    features: np.ndarray     # (n, F)
    window_size: int

    def __post_init__(self) -> None:
        n = len(self.encoded)
        if self.counts.shape[0] != n or self.features.shape[0] != n:
            raise ValueError("encoded vectors, counts and features must describe the same windows")

    def __len__(self) -> int:
        return len(self.encoded)

    @property
    def vectors(self) -> np.ndarray:
        return self.encoded.vectors

    @property
    def window_ids(self) -> np.ndarray:
        return self.encoded.window_ids

    def take(self, index) -> "WindowSet":
        idx = np.asarray(index)
        enc = self.encoded
        return WindowSet(EncodedBatch(enc.vectors[idx], enc.window_ids[idx], enc.encoder_hash, dict(enc.blocks)),
                         self.counts[idx], self.features[idx], self.window_size)

    @classmethod
    def from_parts(cls, encoded: EncodedBatch, wa: WindowArrays, n_bases: int) -> "WindowSet":
        if not np.array_equal(encoded.window_ids, wa.window_ids):
            raise ValueError("encoded windows and raw windows differ")
        return cls(encoded, window_counts(wa, n_bases), window_features(wa, n_bases), wa.window_size)

    @classmethod
    def from_observation(cls, bob: BobObservation, encoder: QuantumVectorEncoder) -> "WindowSet":
        """All complete windows of one of Bob's records (Bob's data only)."""
        require_bob_observation(bob)
        wa = window_arrays_from_observation(bob, encoder.window_size, encoder.catalog)
        return cls.from_parts(encoder.encode_arrays(wa), wa, len(encoder.catalog))

    @classmethod
    def concat(cls, sets: Sequence["WindowSet"]) -> "WindowSet":
        first = sets[0]
        if any(s.encoded.encoder_hash != first.encoded.encoder_hash or s.window_size != first.window_size for s in sets):
            raise ValueError("window sets were encoded differently")
        enc = EncodedBatch(np.concatenate([s.vectors for s in sets]), np.concatenate([s.window_ids for s in sets]),
                           first.encoded.encoder_hash, dict(first.encoded.blocks))
        return cls(enc, np.concatenate([s.counts for s in sets]), np.concatenate([s.features for s in sets]), first.window_size)


# --------------------------------------------------------------------------- decoders
class Decoder(Protocol):
    name: str

    def fit(self, train: WindowSet, labels: np.ndarray) -> "Decoder": ...

    def score(self, test: WindowSet) -> dict[str, np.ndarray]: ...


def _binary(labels) -> np.ndarray:
    y = np.asarray(labels).astype(int)
    if not np.isin(y, (0, 1)).all() or y.min() == y.max():
        raise ValueError("training needs labels 0 and 1, both present")
    return y


def cube_score_name(backend: str, metric: str, preset: str | None = None) -> str:
    return f"cube[{backend}/{metric}]" + (f"[{preset}]" if preset else "")


class CubeDecoder:
    """CubePair trained on the class-0 / class-1 windows; score = -DeltaR (per metric)."""

    def __init__(self, config: HolographicConfig | None = None, metrics: Sequence[str] = RESPONSES,
                 preset: str | None = None, chunk: int = 256) -> None:
        self.config = config or HolographicConfig()
        self.metrics = tuple(metrics)
        self.preset = preset
        self.chunk = int(chunk)
        self.pair = CubePair(self.config)
        self.name = f"cube[{self.config.backend}]" + (f"[{preset}]" if preset else "")

    def _vectors(self, ws: WindowSet) -> EncodedBatch:
        if self.preset is None:
            return ws.encoded
        return ws.encoded.only(EncoderConfig.preset(self.preset).blocks)

    def fit(self, train: WindowSet, labels) -> "CubeDecoder":
        y = _binary(labels)
        vec = self._vectors(train).vectors
        self.pair.cube_0.reset()
        self.pair.cube_1.reset()
        for cls, cube in ((0, self.pair.cube_0), (1, self.pair.cube_1)):
            idx = np.flatnonzero(y == cls)
            for start in range(0, idx.size, self.chunk):
                cube.train(vec[idx[start:start + self.chunk]])
        return self

    def score(self, test: WindowSet) -> dict[str, np.ndarray]:
        vec = self._vectors(test).vectors
        parts: dict[str, list[np.ndarray]] = {m: [] for m in self.metrics}
        for start in range(0, len(vec), self.chunk):
            table = self.pair.delta_table(vec[start:start + self.chunk], self.metrics)
            for m in self.metrics:
                parts[m].append(-table[m])
        return {cube_score_name(self.config.backend, m, self.preset): np.concatenate(parts[m]) for m in self.metrics}


class CountLLRDecoder:
    """Multinomial log-likelihood ratio of the counts n(basis, outcome), conditional on basis."""

    name = "counts_llr"

    def __init__(self, smoothing: float = 0.5) -> None:
        self.smoothing = float(smoothing)
        self.log_ratio: np.ndarray | None = None

    def fit(self, train: WindowSet, labels) -> "CountLLRDecoder":
        y = _binary(labels)
        logp = []
        for cls in (0, 1):
            c = train.counts[y == cls].sum(axis=0) + self.smoothing      # (B, 3)
            logp.append(np.log(c / c.sum(axis=-1, keepdims=True)))
        self.log_ratio = logp[1] - logp[0]
        return self

    def score(self, test: WindowSet) -> dict[str, np.ndarray]:
        if self.log_ratio is None:
            raise RuntimeError("decoder is not fitted")
        return {self.name: np.einsum("nbo,bo->n", test.counts, self.log_ratio)}


class FeatureLDADecoder:
    """Fisher LDA on standardised classical window statistics (ridge-regularised)."""

    name = "features_lda"

    def __init__(self, ridge: float = 1e-3) -> None:
        self.ridge = float(ridge)
        self.w: np.ndarray | None = None

    def fit(self, train: WindowSet, labels) -> "FeatureLDADecoder":
        y = _binary(labels)
        x = train.features
        self.mu = x.mean(axis=0)
        self.sd = np.where(x.std(axis=0) > 0, x.std(axis=0), 1.0)
        z = (x - self.mu) / self.sd
        m0, m1 = z[y == 0].mean(axis=0), z[y == 1].mean(axis=0)
        cov = (np.cov(z[y == 0], rowvar=False) * ((y == 0).sum() - 1) + np.cov(z[y == 1], rowvar=False) * ((y == 1).sum() - 1)) \
            / max(len(y) - 2, 1)
        cov = np.atleast_2d(cov) + self.ridge * np.eye(z.shape[1])
        self.w = np.linalg.solve(cov, m1 - m0)
        self.mid = (m0 + m1) / 2.0
        return self

    def score(self, test: WindowSet) -> dict[str, np.ndarray]:
        if self.w is None:
            raise RuntimeError("decoder is not fitted")
        z = (test.features - self.mu) / self.sd
        return {self.name: (z - self.mid) @ self.w}


class CentroidDecoder:
    """Cosine nearest-class-mean of the encoded vectors (holography with the binding removed)."""

    name = "centroid"

    def __init__(self, chunk: int = 512) -> None:
        self.chunk = int(chunk)
        self.means: list[np.ndarray] | None = None

    @staticmethod
    def _unit(v: np.ndarray) -> np.ndarray:
        v = v.astype(np.complex128)
        n = np.linalg.norm(v, axis=-1, keepdims=True)
        return v / np.where(n > 0, n, 1.0)

    def fit(self, train: WindowSet, labels) -> "CentroidDecoder":
        y = _binary(labels)
        means = []
        for cls in (0, 1):
            idx = np.flatnonzero(y == cls)
            total = np.zeros(train.vectors.shape[1], dtype=np.complex128)
            for start in range(0, idx.size, self.chunk):
                total += self._unit(train.vectors[idx[start:start + self.chunk]]).sum(axis=0)
            means.append(total / np.linalg.norm(total))
        self.means = means
        return self

    def score(self, test: WindowSet) -> dict[str, np.ndarray]:
        if self.means is None:
            raise RuntimeError("decoder is not fitted")
        out = []
        for start in range(0, len(test), self.chunk):
            q = self._unit(test.vectors[start:start + self.chunk])
            out.append(np.real(q @ np.conj(self.means[1])) - np.real(q @ np.conj(self.means[0])))
        return {self.name: np.concatenate(out)}


BASELINES = {"counts_llr": CountLLRDecoder, "features_lda": FeatureLDADecoder, "centroid": CentroidDecoder}


def build_decoders(*, backends: Sequence[str], responses: Sequence[str], baselines: Sequence[str],
                   holographic: dict | None = None, presets: Sequence[str] = (), preset_backend: str = "fhrr",
                   preset_responses: Sequence[str] = ("correlation",)) -> list:
    """Decoder objects for a list of cube backends, baselines and encoder-block ablations."""
    hk = dict(holographic or {})
    out: list = [CubeDecoder(HolographicConfig(backend=b, **hk), metrics=responses) for b in backends]
    out += [BASELINES[name]() for name in baselines]
    out += [CubeDecoder(HolographicConfig(backend=preset_backend, **hk), metrics=preset_responses, preset=p) for p in presets]
    return out


def fit_and_score(decoders: Sequence, train: WindowSet, train_labels, test: WindowSet) -> dict[str, np.ndarray]:
    """Fit every decoder on the training windows, then score the test windows (no test labels)."""
    scores: dict[str, np.ndarray] = {}
    for dec in decoders:
        dec.fit(train, train_labels)
        for name, values in dec.score(test).items():
            if name in scores:
                raise ValueError(f"duplicate score name {name!r}")
            scores[name] = np.asarray(values, dtype=float)
    return scores
