"""End-to-end: every experiment runs, validates and writes the expected files."""
import json

import pytest

from holo_quant.cli import main
from holo_quant.config import ExperimentConfig, QuantumConfig
from holo_quant.data.schemas import BOB_OBSERVATION_FIELDS
from holo_quant.data.storage import load_arrays
from holo_quant.experiments import EXPERIMENTS, save_result

SMALL = ExperimentConfig(
    quantum=QuantumConfig(seed=7, n_pairs=24_000),
    pairs_per_noise_point=8_000,
    noise_grid=(0.0, 0.1, 0.3),
    alpha=1e-3,
)


@pytest.mark.parametrize("key", list(EXPERIMENTS))
def test_experiment_runs_validates_and_saves(key, tmp_path):
    result = EXPERIMENTS[key](SMALL).run()
    assert result.validation.passed, [c.summary for c in result.validation.failed]
    paths = save_result(result, tmp_path)
    report = json.loads((tmp_path / "results" / result.run_id / "experiment_report.json").read_text(encoding="utf-8"))
    validation = json.loads((tmp_path / "results" / result.run_id / "validation_report.json").read_text(encoding="utf-8"))
    assert report["seed"] == 7 and report["validation_passed"] is True
    assert validation["passed"] is True and validation["n_checks"] == len(result.validation.checks)
    for series in result.batches:
        bob_file = tmp_path / "raw" / result.run_id / series / "bob_observations.npz"
        assert set(load_arrays(bob_file)) == set(BOB_OBSERVATION_FIELDS)
    assert (tmp_path / "raw" / result.run_id / "bell_source.npz").exists()
    assert paths["results"].endswith(result.run_id)


def test_block_design_runs():
    cfg = ExperimentConfig(quantum=QuantumConfig(n_pairs=24_000), design="blocks", block_size=250, alpha=1e-3)
    result = EXPERIMENTS["A"](cfg).run()
    assert result.validation.passed
    blocks = result.batches["main"].truth.block_id
    assert blocks.max() + 1 == 24_000 // 250


def test_cli(tmp_path, capsys):
    code = main(["run", "A", "--pairs", "8000", "--alpha", "0.001", "--out", str(tmp_path)])
    out = capsys.readouterr().out
    assert code == 0 and "[PASSED] A_local_ops" in out
