"""Vectron HoloEngine: port of the user's existing engine + adapter to ``HoloBackend``.

Origin: ``Vectron_Quantum/VQ_Engine/core/vectron_holography_v75.py`` (class ``HoloEngine``):

* ``whiten(vec)``     = ifft(F(vec) / (|F(vec)| + 1e-9)).real   — flat (phase-only) spectrum
* ``bind(key, value)``= whiten(ifft(F(key) F(value)).real)       — convolution + whitening

Binding therefore keeps only the PHASE spectrum of the bound pair: a holographic memory built
with it stores phase-only images, and a read-out is a phase-only matched filter.

Additions made here (the original has no inverse):

* ``unbind(bound, key)`` = ifft(F(bound) conj(F(key)) / |F(key)|).real — removes the key phase
  exactly: unbind(bind(K, x), K) = whiten(x);
* batching over leading axes (the original functions already transform along the last axis);
* loading of the ORIGINAL module without its import-time ``logging.basicConfig`` side effect,
  so the external engine can be used instead of the port (``source="external"``).
"""
from __future__ import annotations

import importlib.util
import logging
import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .backend import BackendBase, complex_to_real

WHITEN_EPS = 1e-9  # same constant as the original


class VectronHoloEngine:
    """Port of Vectron's HoloEngine (identical whiten / bind) with an exact phase inverse."""

    @staticmethod
    def whiten(vec: np.ndarray) -> np.ndarray:
        f = np.fft.fft(vec)
        return np.fft.ifft(f / (np.abs(f) + WHITEN_EPS)).real

    @staticmethod
    def bind(key_vec: np.ndarray, value_vec: np.ndarray) -> np.ndarray:
        f_key = np.fft.fft(key_vec)
        f_val = np.fft.fft(value_vec)
        return VectronHoloEngine.whiten(np.fft.ifft(f_key * f_val).real)

    @staticmethod
    def unbind(bound_vec: np.ndarray, key_vec: np.ndarray) -> np.ndarray:
        f_key = np.fft.fft(key_vec)
        return np.fft.ifft(np.fft.fft(bound_vec) * np.conj(f_key) / (np.abs(f_key) + WHITEN_EPS)).real


def default_vectron_path() -> Path:
    env = os.environ.get("HOLO_QUANT_VECTRON_PATH")
    if env:
        return Path(env)
    repo_root = Path(__file__).resolve().parents[3]
    return repo_root.parent / "Vectron_Quantum" / "VQ_Engine" / "core" / "vectron_holography_v75.py"


@contextmanager
def _no_logging_configuration():
    original = logging.basicConfig
    logging.basicConfig = lambda *args, **kwargs: None  # the module configures root logging at import
    try:
        yield
    finally:
        logging.basicConfig = original


def load_external_holoengine(path: str | Path | None = None):
    """Import ``HoloEngine`` from the original Vectron file (its ``__main__`` block is not run)."""
    path = Path(path) if path else default_vectron_path()
    if not path.exists():
        raise FileNotFoundError(f"Vectron engine not found at {path} (set HOLO_QUANT_VECTRON_PATH)")
    spec = importlib.util.spec_from_file_location("holo_quant_external_vectron", path)
    module = importlib.util.module_from_spec(spec)
    with _no_logging_configuration():
        spec.loader.exec_module(module)
    return module.HoloEngine


class VectronBackend(BackendBase):
    name = "vectron"

    def __init__(self, dimension: int, source: str = "ported", path: str | Path | None = None) -> None:
        self.dimension = int(dimension)
        self.internal_dimension = 2 * self.dimension
        self.source = source
        if source == "ported":
            self.engine = VectronHoloEngine
        elif source == "external":
            self.engine = load_external_holoengine(path)
        else:
            raise ValueError(f"unknown Vectron source {source!r}")

    def prepare(self, vectors: np.ndarray) -> np.ndarray:
        return complex_to_real(self._check_external(vectors))

    def random_vector(self, rng: np.random.Generator) -> np.ndarray:
        return self.engine.whiten(rng.standard_normal(self.internal_dimension))

    def bind(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        # the engine transforms along the last axis; leading axes broadcast in the spectral product
        return self.engine.bind(np.asarray(a, dtype=float), np.asarray(b, dtype=float))

    def unbind(self, bound: np.ndarray, key: np.ndarray) -> np.ndarray:
        return VectronHoloEngine.unbind(bound, key)

    def whiten(self, v: np.ndarray) -> np.ndarray:
        return self.engine.whiten(v)

    def inner(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.sum(np.asarray(a) * np.asarray(b), axis=-1)
