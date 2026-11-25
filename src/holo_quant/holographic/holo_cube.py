"""HoloCube: holographic associative memory of one class of Bob's windows.

Recording: every training pattern x_i (encoded window) is bound to the cube key K and superposed
into ONE hologram

    H = sum_i w_i bind(K, x_i),      w_i = decay^(age of item i)

Read-out: the class image P = unbind(H, K) / sum_i w_i. What survives recording depends on the
backend: FHRR (exact; P = weighted mean of the patterns), classical HRR with Gaussian keys
(P is a noisy, spectrally filtered mean), Vectron (each pattern is stored phase-only).

``response(q)`` measures the resonance of a query with the class image (see ``resonance``);
``recall(q)`` returns the component of q that the cube recognises, <q, P_hat> P_hat, whose
energy relative to |q|^2 is the "energy" response.

A cube is label-agnostic: it only ever sees arrays of vectors. Which windows go to which cube is
decided outside (analysis layer).
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from ..config import HolographicConfig, config_hash
from ..encoding.base import EncodedBatch
from ..rng import RngStreams
from .holo_engine import HoloEngine
from .resonance import RESPONSES, ResponseComponents, check_metric, response_values


def as_vectors(x) -> np.ndarray:
    if isinstance(x, EncodedBatch):
        return x.vectors
    v = np.asarray(x)
    return v[None, :] if v.ndim == 1 else v


class HoloCube:
    def __init__(self, config: HolographicConfig | None = None, cube_id: str = "cube_0", engine: HoloEngine | None = None) -> None:
        self.config = config or HolographicConfig()
        self.cube_id = str(cube_id)
        self.engine = engine or HoloEngine.from_config(self.config)
        # The key depends on the configuration only (NOT on cube_id): both cubes of a pair share it.
        rng = RngStreams(self.config.key_seed).child("holocube").child(self.engine.name).get("codebook")
        self.key = self.engine.random_vector(rng)
        self.key.setflags(write=False)
        self.config_hash = config_hash(self.config)
        self.reset()

    # ------------------------------------------------------------------ memory
    def reset(self) -> None:
        dtype = np.complex128 if self.engine.name == "fhrr" else np.float64
        self._hologram = np.zeros(self.engine.internal_dimension, dtype=dtype)
        self._weight = 0.0
        self._n_items = 0
        self._prototype = None

    @property
    def n_items(self) -> int:
        return self._n_items

    @property
    def is_trained(self) -> bool:
        return self._n_items > 0

    @property
    def hologram(self) -> np.ndarray:
        view = self._hologram.view()
        view.setflags(write=False)
        return view

    def _prepare(self, vectors) -> np.ndarray:
        x = self.engine.encode(as_vectors(vectors))
        if self.config.item_normalization == "unit":
            x = self.engine.normalize(x)
        return x

    def train(self, vectors) -> "HoloCube":
        x = self._prepare(vectors)
        n = x.shape[0]
        if n == 0:
            return self
        decay = float(self.config.decay)
        weights = decay ** np.arange(n - 1, -1, -1, dtype=float)
        bound = self.engine.bind(self.key[None, :], x)
        self._hologram = decay**n * self._hologram + self.engine.bundle(bound, weights)
        self._weight = decay**n * self._weight + float(weights.sum())
        self._n_items += n
        self._prototype = None
        return self

    def prototype(self) -> np.ndarray:
        """Class image P read out of the hologram (internal representation)."""
        if not self.is_trained:
            raise RuntimeError(f"{self.cube_id} has not been trained")
        if self._prototype is None:
            p = self.engine.unbind(self._hologram, self.key) / self._weight
            p.setflags(write=False)
            self._prototype = p
        return self._prototype

    # ------------------------------------------------------------------ read-out
    def _queries(self, query, metric: str) -> np.ndarray:
        """Internal queries. Only ``distance`` depends on the scale of q: with unit item
        normalisation the queries are normalised like the stored items (the other metrics are
        scale-invariant in q)."""
        q = self.engine.encode(as_vectors(query))
        if self.config.item_normalization == "unit" and metric == "distance":
            q = self.engine.normalize(q)
        return q

    def recall(self, query=None) -> np.ndarray:
        """Without a query: the class image. With queries: <q, P_hat> P_hat for each query."""
        p = self.prototype()
        if query is None:
            return p
        p_hat = self.engine.normalize(p)
        q = self.engine.encode(as_vectors(query))
        return self.engine.inner(q, p_hat)[:, None] * p_hat[None, :]

    def responses(self, queries, metric: str | None = None) -> np.ndarray:
        metric = check_metric(metric or self.config.response)
        return response_values(self.engine, self.prototype(), self._queries(queries, metric), metric)

    def response_table(self, queries, metrics: Sequence[str] = RESPONSES) -> dict[str, np.ndarray]:
        """Several response metrics from ONE preparation of the queries (identical values to
        ``responses(queries, m)`` for every m)."""
        metrics = [check_metric(m) for m in metrics]
        q = self.engine.encode(as_vectors(queries))
        comp = ResponseComponents.compute(self.engine, self.prototype(), q)
        out = {}
        for m in metrics:
            if m == "distance" and self.config.item_normalization == "unit":
                unit = ResponseComponents(np.ones_like(comp.q_norm), comp.inner / np.where(comp.q_norm > 0, comp.q_norm, 1.0), comp.p_norm)
                out[m] = unit.value(m)
            else:
                out[m] = comp.value(m)
        return out

    def response(self, query, metric: str | None = None) -> float:
        r = self.responses(query, metric)
        if r.shape != (1,):
            raise ValueError("response() takes one query; use responses() for batches")
        return float(r[0])

    # ------------------------------------------------------------------ persistence
    def state_dict(self) -> dict[str, np.ndarray]:
        return {
            "cube_id": np.array(self.cube_id, dtype=np.str_),
            "config_hash": np.array(self.config_hash, dtype=np.str_),
            "hologram": self._hologram.copy(),
            "weight": np.array(self._weight),
            "n_items": np.array(self._n_items),
        }

    def load_state_dict(self, state: dict) -> "HoloCube":
        if str(np.asarray(state["config_hash"]).item()) != self.config_hash:
            raise ValueError("state was produced with a different HolographicConfig")
        hologram = np.asarray(state["hologram"])
        if hologram.shape != self._hologram.shape:
            raise ValueError("hologram shape mismatch")
        self._hologram = hologram.astype(self._hologram.dtype, copy=True)
        self._weight = float(np.asarray(state["weight"]))
        self._n_items = int(np.asarray(state["n_items"]))
        self.cube_id = str(np.asarray(state["cube_id"]).item())
        self._prototype = None
        return self

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **self.state_dict())

    @classmethod
    def load(cls, path: str | Path, config: HolographicConfig | None = None) -> "HoloCube":
        with np.load(Path(path), allow_pickle=False) as z:
            state = {k: z[k] for k in z.files}
        return cls(config, str(state["cube_id"].item())).load_state_dict(state)

    def __repr__(self) -> str:
        return f"HoloCube(id={self.cube_id!r}, backend={self.engine.name!r}, items={self._n_items})"
