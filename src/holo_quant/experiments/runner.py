"""Registry and runner of experiments A-D."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

from ..config import ExperimentConfig
from .base import Experiment, ExperimentResult, save_result
from .exp_a_local_ops import ExperimentA
from .exp_b_steering import ExperimentB
from .exp_c_noise import ExperimentC
from .exp_d_classical import ExperimentD

EXPERIMENTS: dict[str, type[Experiment]] = {"A": ExperimentA, "B": ExperimentB, "C": ExperimentC, "D": ExperimentD}


def run_experiments(
    keys: Iterable[str],
    config: ExperimentConfig | None = None,
    *,
    save: bool = True,
    output_root: Path | str | None = None,
) -> list[tuple[ExperimentResult, dict[str, str] | None]]:
    config = config or ExperimentConfig()
    out = []
    for key in keys:
        cls = EXPERIMENTS[key.upper()]
        result = cls(config).run()
        paths = save_result(result, output_root) if save else None
        out.append((result, paths))
    return out
