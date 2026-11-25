"""Common experiment machinery: configuration, RNG namespaces, result container, saving."""
from __future__ import annotations

import platform
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import numpy as np

from .. import __version__
from ..analysis.stats import wilson_interval
from ..analysis.validation import ValidationReport
from ..config import ExperimentConfig, NoiseConfig, config_hash
from ..data.schemas import BobObservation, PairBatch
from ..data.storage import array_digest, save_arrays, save_batch, write_json
from ..quantum.bases import MeasurementBasis
from ..quantum.engine import QuantumEngine, make_engine
from ..quantum.sources import BellSource
from ..rng import RngStreams


@dataclass
class ExperimentResult:
    name: str
    run_id: str
    config: ExperimentConfig
    batches: dict[str, PairBatch]
    report: dict
    validation: ValidationReport
    extra_arrays: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    runtime_s: float = 0.0


class Experiment(ABC):
    name: ClassVar[str] = "experiment"
    title: ClassVar[str] = ""

    def __init__(self, config: ExperimentConfig | None = None) -> None:
        self.config = config or ExperimentConfig()

    @property
    def qc(self):
        return self.config.quantum

    def run_id(self) -> str:
        return f"{self.name}_s{self.qc.seed}_{config_hash(self.config)[:8]}"

    def streams(self) -> RngStreams:
        """Independent RNG namespace of this experiment."""
        return RngStreams(self.qc.seed).child(self.name)

    def source(self) -> BellSource:
        return BellSource(self.qc.bell_state, werner_p=self.qc.noise.source_werner)

    def engine(self, kind: str | None = None, noise: NoiseConfig | None = None) -> QuantumEngine:
        return make_engine(kind or self.qc.engine, self.source(), self.qc.noise if noise is None else noise)

    def bob_bases(self) -> tuple[MeasurementBasis, ...]:
        return tuple(MeasurementBasis.preset(b) for b in self.qc.bob_bases)

    def run(self) -> ExperimentResult:
        t0 = time.perf_counter()
        result = self._run()
        result.runtime_s = time.perf_counter() - t0
        result.report["runtime_s"] = result.runtime_s
        return result

    @abstractmethod
    def _run(self) -> ExperimentResult: ...

    def header(self) -> dict:
        return {
            "experiment": self.name,
            "title": self.title,
            "run_id": self.run_id(),
            "seed": self.qc.seed,
            "config": self.config,
            "config_hash": config_hash(self.config),
            "software": {
                "holo_quant": __version__,
                "numpy": np.__version__,
                "python": platform.python_version(),
            },
        }

    def bell_source_arrays(self, noise: NoiseConfig | None = None) -> dict[str, np.ndarray]:
        from ..quantum import theory

        src = self.source()
        return {
            "rho_source": src.create_pair().rho,
            "rho_after_channels": theory.noisy_pair_state(src, self.qc.noise if noise is None else noise).rho,
            "state_type": np.array(src.state_type, dtype=np.str_),
            "werner_p": np.array(src.werner_p),
        }


def bob_distribution(bob: BobObservation) -> dict:
    """What Bob alone can compute: per-basis outcome frequencies."""
    counts = bob.counts()
    out = {}
    for j, name in enumerate(bob.basis_catalog):
        n0, n1, nc = (int(x) for x in counts[j])
        det = n0 + n1
        lo, hi = wilson_interval(n0, det)
        out[name] = {
            "n_events": n0 + n1 + nc,
            "n0": n0,
            "n1": n1,
            "n_no_click": nc,
            "p0": n0 / det if det else None,
            "p0_ci95": [float(lo), float(hi)],
        }
    return out


def save_result(result: ExperimentResult, root: Path | str | None = None) -> dict[str, str]:
    """Write raw layers, extra arrays, experiment_report.json and validation_report.json."""
    root = Path(root if root is not None else result.config.output_dir)
    raw_dir = root / "raw" / result.run_id
    res_dir = root / "results" / result.run_id
    manifests = {}
    for key, batch in result.batches.items():
        manifests[key] = save_batch(batch, raw_dir / key, include_diagnostics=result.config.save_diagnostics)
    extra = {}
    for key, arrays in result.extra_arrays.items():
        extra[key] = {"file": f"{key}.npz", "sha256": save_arrays(raw_dir / f"{key}.npz", arrays)}
    write_json(raw_dir / "manifest.json", {"run_id": result.run_id, "series": manifests, "extra": extra})
    report = dict(result.report)
    report["files"] = {"raw_dir": str(raw_dir), "series": list(manifests), "extra": list(extra)}
    report["validation_passed"] = result.validation.passed
    write_json(res_dir / "experiment_report.json", report)
    write_json(res_dir / "validation_report.json", {"run_id": result.run_id, **result.validation.to_dict()})
    return {"raw": str(raw_dir), "results": str(res_dir)}


def digest_batches(result: ExperimentResult) -> dict[str, str]:
    """Content hash of every series (reproducibility checks)."""
    out = {}
    for key, batch in result.batches.items():
        arrays = {**{f"bob.{k}": v for k, v in batch.bob.to_arrays().items()},
                  **{f"truth.{k}": v for k, v in batch.truth.to_arrays().items()},
                  **{f"diag.{k}": v for k, v in batch.diag.to_arrays().items()}}
        out[key] = array_digest(arrays)
    return out
