"""Experiment configuration.

All configs are frozen dataclasses (pure data). ``to_jsonable`` / ``config_hash`` make every
run self-describing and reproducible: the hash of the full configuration is part of the run id.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

DEFAULT_NOISE_GRID: tuple[float, ...] = (0.0, 0.01, 0.05, 0.1, 0.2, 0.3)
NOISE_TYPES: tuple[str, ...] = (
    "depolarizing",
    "dephasing",
    "phase_noise",
    "amplitude_damping",
    "detector_flip",
    "loss",
)


def _check_probability(name: str, value: float) -> None:
    value = float(value)
    if not (0.0 <= value <= 1.0):
        raise ValueError(f"{name} must lie in [0, 1], got {value!r}")


@dataclass(frozen=True)
class SideNoise:
    """Noise acting on ONE side (transmission line to that lab + its detector).

    Quantum channels are applied to the qubit in this order:
    amplitude damping -> dephasing -> depolarizing -> per-pair random phase.
    Detector effects are classical and act on the sampled outcome.
    """

    depolarizing: float = 0.0       # rho -> (1-p) rho + p I/2
    dephasing: float = 0.0          # off-diagonal elements multiplied by (1-p)
    amplitude_damping: float = 0.0  # gamma
    phase_sigma: float = 0.0        # per-pair random Rz(phi), phi ~ N(0, sigma^2)
    detector_flip: float = 0.0      # symmetric classical readout error
    loss: float = 0.0               # probability that the detector does not click

    def __post_init__(self) -> None:
        for name in ("depolarizing", "dephasing", "amplitude_damping", "detector_flip", "loss"):
            _check_probability(name, getattr(self, name))
        if not (math.isfinite(self.phase_sigma) and self.phase_sigma >= 0.0):
            raise ValueError(f"phase_sigma must be a finite non-negative number, got {self.phase_sigma!r}")

    @property
    def has_quantum_noise(self) -> bool:
        return any(v > 0 for v in (self.depolarizing, self.dephasing, self.amplitude_damping, self.phase_sigma))

    @property
    def has_detector_noise(self) -> bool:
        return self.detector_flip > 0 or self.loss > 0


@dataclass(frozen=True)
class NoiseConfig:
    alice: SideNoise = field(default_factory=SideNoise)
    bob: SideNoise = field(default_factory=SideNoise)
    source_werner: float = 0.0  # global white noise at the source: rho -> (1-p) rho + p I/4

    def __post_init__(self) -> None:
        _check_probability("source_werner", self.source_werner)

    @classmethod
    def bob_only(cls, **kwargs: float) -> "NoiseConfig":
        return cls(bob=SideNoise(**kwargs))

    @property
    def has_quantum_noise(self) -> bool:
        return self.source_werner > 0 or self.alice.has_quantum_noise or self.bob.has_quantum_noise


@dataclass(frozen=True)
class QuantumConfig:
    seed: int = 42
    n_pairs: int = 240_000  # independently prepared pairs (NOT repeated measurements of one pair)
    bell_state: str = "PHI_PLUS"
    alice_operations: tuple[str, ...] = ("I", "X", "Y", "Z", "H", "RX", "RY", "RZ")
    rotation_theta: float = math.pi / 3
    bob_bases: tuple[str, ...] = ("X", "Y", "Z")
    engine: Literal["local", "causal"] = "local"
    noise: NoiseConfig = field(default_factory=NoiseConfig)

    def __post_init__(self) -> None:
        if int(self.seed) < 0:
            raise ValueError("seed must be non-negative")
        if int(self.n_pairs) <= 0:
            raise ValueError("n_pairs must be positive")
        if self.engine not in ("local", "causal"):
            raise ValueError(f"engine must be 'local' or 'causal', got {self.engine!r}")


@dataclass(frozen=True)
class ExperimentConfig:
    quantum: QuantumConfig = field(default_factory=QuantumConfig)
    design: Literal["per_pair", "blocks"] = "per_pair"
    block_size: int = 250
    alpha: float = 0.01               # family-wise error rate per test family (Holm)
    equivalence_alpha: float = 0.05   # one-sided level of the TOST equivalence bound
    z_tolerance: float = 5.0          # sigma tolerance for comparisons with exact theory
    noise_grid: tuple[float, ...] = DEFAULT_NOISE_GRID
    noise_types: tuple[str, ...] = NOISE_TYPES
    pairs_per_noise_point: int = 50_000
    save_diagnostics: bool = True
    output_dir: str = "datasets"

    def __post_init__(self) -> None:
        if self.design not in ("per_pair", "blocks"):
            raise ValueError(f"unknown design {self.design!r}")
        if int(self.block_size) <= 0:
            raise ValueError("block_size must be positive")
        unknown = set(self.noise_types) - set(NOISE_TYPES)
        if unknown:
            raise ValueError(f"unknown noise types: {sorted(unknown)}")
        for p in self.noise_grid:
            _check_probability("noise_grid entry", p)
            if p >= 1.0:
                raise ValueError("noise_grid entries must be < 1")


ENCODING_BLOCKS: tuple[str, ...] = (
    "raw",         # one-hot (basis, outcome | no click) at every position of the window
    "centered",    # per-basis sign sequences with the window mean removed
    "stats",       # standardised statistics: sign imbalance, autocorrelations, runs, losses
    "basis_hist",  # empirical distribution of (basis, outcome | no click)
    "spectrum",    # |FFT| of the centred per-basis sequences (amplitudes A_k)
    "phase",       # exp(i phi_k) of the same FFT coefficients (H_k = A_k exp(i phi_k))
    "hrr_seq",     # holographic sequence code: sum_t s_t roll(K_basis, t)
    "hrr_bag",     # holographic code without positions: sum_t s_t K_basis
)
ENCODING_PRESETS: dict[str, tuple[str, ...]] = {
    "hybrid": ENCODING_BLOCKS,
    "hrr": ("hrr_seq", "hrr_bag"),
    "fft": ("centered", "spectrum", "phase"),
    "statistics": ("stats", "basis_hist"),
}


@dataclass(frozen=True)
class EncoderConfig:
    """Stage 2: mapping of a window of Bob's observations to a ``dimension``-long complex vector."""

    dimension: int = 16_384
    window_size: int = 250
    bob_bases: tuple[str, ...] = ("X", "Y", "Z")
    blocks: tuple[str, ...] = ENCODING_BLOCKS
    hrr_seq_dim: int = 8_192          # FFT-friendly size of the sequence code; hrr_bag takes the remainder
    autocorr_lags: int = 8
    block_norm: Literal["fixed", "unit"] = "fixed"  # fixed: data-independent constants (linear code)
    normalize: bool = True            # divide by sqrt(number of blocks): expected unit norm
    codebook_seed: int = 1            # holographic keys; independent of experiment seeds by design
    dtype: Literal["complex64", "complex128"] = "complex64"
    chunk_windows: int = 64

    def __post_init__(self) -> None:
        unknown = set(self.blocks) - set(ENCODING_BLOCKS)
        if unknown:
            raise ValueError(f"unknown encoding blocks: {sorted(unknown)}")
        if not self.blocks:
            raise ValueError("at least one encoding block is required")
        object.__setattr__(self, "blocks", tuple(b for b in ENCODING_BLOCKS if b in self.blocks))
        object.__setattr__(self, "bob_bases", tuple(self.bob_bases))
        if len(set(self.bob_bases)) != len(self.bob_bases) or not self.bob_bases:
            raise ValueError("bob_bases must be non-empty and unique")
        if int(self.window_size) < 2:
            raise ValueError("window_size must be at least 2")
        if not 0 <= int(self.autocorr_lags) < int(self.window_size):
            raise ValueError("autocorr_lags must lie in [0, window_size)")
        if "hrr_seq" in self.blocks and int(self.hrr_seq_dim) < int(self.window_size):
            raise ValueError("hrr_seq_dim must be >= window_size (distinct cyclic positions)")
        if self.block_norm not in ("fixed", "unit"):
            raise ValueError(f"unknown block_norm {self.block_norm!r}")
        if self.dtype not in ("complex64", "complex128"):
            raise ValueError(f"unknown dtype {self.dtype!r}")
        if int(self.chunk_windows) <= 0 or int(self.dimension) <= 0:
            raise ValueError("dimension and chunk_windows must be positive")

    @classmethod
    def preset(cls, name: str, **kwargs: Any) -> "EncoderConfig":
        if name not in ENCODING_PRESETS:
            raise ValueError(f"unknown preset {name!r}; available: {tuple(ENCODING_PRESETS)}")
        return cls(blocks=ENCODING_PRESETS[name], **kwargs)


HOLO_BACKENDS: tuple[str, ...] = ("fhrr", "hrr", "vectron")
HOLO_RESPONSES: tuple[str, ...] = ("correlation", "amplitude", "energy", "distance")


@dataclass(frozen=True)
class HolographicConfig:
    """Stage 3: HoloEngine backend and HoloCube memory / response. Not used by the quantum core.

    Both cubes of a pair are built from the SAME config: identical backend, hyperparameters and
    cube key; they differ only in what they are trained on.
    """

    dimension: int = 16_384
    backend: Literal["fhrr", "hrr", "vectron"] = "fhrr"
    response: Literal["correlation", "amplitude", "energy", "distance"] = "correlation"
    item_normalization: Literal["none", "unit"] = "unit"   # normalise every stored pattern
    decay: float = 1.0               # online forgetting: older items are weighted decay^age
    key_seed: int = 7                # cube key (shared by both cubes)
    hrr_unitary_keys: bool = False   # hrr backend: unitary keys -> exact unbinding
    vectron_source: Literal["ported", "external"] = "ported"
    vectron_path: str | None = None  # external Vectron module (default: env or ../Vectron_Quantum/...)

    def __post_init__(self) -> None:
        if self.backend not in HOLO_BACKENDS:
            raise ValueError(f"unknown backend {self.backend!r}; available: {HOLO_BACKENDS}")
        if self.response not in HOLO_RESPONSES:
            raise ValueError(f"unknown response {self.response!r}; available: {HOLO_RESPONSES}")
        if self.item_normalization not in ("none", "unit"):
            raise ValueError(f"unknown item_normalization {self.item_normalization!r}")
        if not (0.0 < float(self.decay) <= 1.0):
            raise ValueError("decay must lie in (0, 1]")
        if self.vectron_source not in ("ported", "external"):
            raise ValueError(f"unknown vectron_source {self.vectron_source!r}")
        if int(self.dimension) <= 0:
            raise ValueError("dimension must be positive")


def to_jsonable(obj: Any) -> Any:
    """Convert configs / reports (dataclasses, numpy types, tuples) into JSON-safe values."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, (complex, np.complexfloating)):
        return {"re": to_jsonable(complex(obj).real), "im": to_jsonable(complex(obj).imag)}
    if isinstance(obj, Path):
        return str(obj)
    if obj is None or isinstance(obj, str):
        return obj
    return str(obj)


def config_hash(obj: Any, length: int = 12) -> str:
    payload = json.dumps(to_jsonable(obj), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]
