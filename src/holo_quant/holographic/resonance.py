"""Response (resonance) metrics of a cube's class image P to queries q.

With P_hat = P / |P| and c = <q, P_hat> (complex for FHRR, real otherwise):

* correlation  R = Re c / |q|           (signed cosine resonance)
* amplitude    R = |c| / |q|            (phase-insensitive amplitude of the response)
* energy       R = |c|^2 / |q|^2        (energy of the recalled component c P_hat relative to |q|^2)
* distance     R = -|q - P|^2           (nearest-prototype: higher = closer)

All four are functions of the same three numbers (|q|, <q, P>, |P|), so ``ResponseComponents``
computes them once and every metric is derived from it (``HoloCube.response_table``).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .holo_engine import HoloEngine

RESPONSES = ("correlation", "amplitude", "energy", "distance")


def check_metric(metric: str) -> str:
    if metric not in RESPONSES:
        raise ValueError(f"unknown response {metric!r}; available: {RESPONSES}")
    return metric


@dataclass(frozen=True)
class ResponseComponents:
    q_norm: np.ndarray      # |q| per query
    inner: np.ndarray       # <q, P> per query (complex for FHRR)
    p_norm: float           # |P|

    @classmethod
    def compute(cls, engine: HoloEngine, prototype: np.ndarray, queries: np.ndarray) -> "ResponseComponents":
        p_norm = float(engine.norm(prototype))
        if p_norm == 0:
            raise RuntimeError("the cube's memory is empty")
        return cls(engine.norm(queries), engine.inner(queries, prototype), p_norm)

    def value(self, metric: str) -> np.ndarray:
        check_metric(metric)
        if metric == "distance":
            return -(self.q_norm**2 + self.p_norm**2 - 2.0 * np.real(self.inner))
        c = self.inner / self.p_norm
        safe = np.where(self.q_norm > 0, self.q_norm, 1.0)
        if metric == "correlation":
            return np.real(c) / safe
        if metric == "amplitude":
            return np.abs(c) / safe
        return (np.abs(c) / safe) ** 2


def response_values(engine: HoloEngine, prototype: np.ndarray, queries: np.ndarray, metric: str) -> np.ndarray:
    check_metric(metric)
    return ResponseComponents.compute(engine, prototype, queries).value(metric)
