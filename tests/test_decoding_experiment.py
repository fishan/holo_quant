"""Experiment E (stage 4) end to end on tiny, exploratory configurations."""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from holo_quant.analysis.decoders import CountLLRDecoder, WindowSet
from holo_quant.cli import main as cli_main
from holo_quant.config import EncoderConfig, ExperimentConfig, QuantumConfig
from holo_quant.encoding import QuantumVectorEncoder
from holo_quant.encoding.pipeline import encode_run
from holo_quant.experiments import ExperimentA, ExperimentB, save_result
from holo_quant.experiments.exp_e_decoding import (
    DecodingExperiment,
    Split,
    alice_condition,
    contrast_key,
    resolve_label,
)
from holo_quant.experiments.preregistration import Preregistration
from holo_quant.quantum import LocalEngine, MeasurementBasis, build_schedule
from holo_quant.rng import RngStreams

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "preregistration.yaml"


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    """Tiny stage-1 style datasets (blocks design, encoded) standing in for the real ones."""
    root = tmp_path_factory.mktemp("datasets")
    ids = {}
    for cls, n_labels in ((ExperimentA, 8), (ExperimentB, 3)):
        cfg = ExperimentConfig(quantum=QuantumConfig(seed=5, n_pairs=250 * n_labels * 4), design="blocks",
                               block_size=250, save_diagnostics=False, output_dir=str(root))
        result = cls(cfg).run()
        paths = save_result(result, root)
        encode_run(Path(paths["raw"]), series=["main"], encoder=QuantumVectorEncoder(), output_root=root / "encoded")
        ids[cls.name] = result.run_id
    return root, ids


def small_prereg(ids: dict) -> Preregistration:
    base = Preregistration.load(PREREG, allow_exploratory=True).quick(6, 6)
    return base.with_overrides({
        "families.E0_stored.datasets": [
            {"run": ids["A_local_ops"], "series": "main", "contrasts": [["I", "X"], ["I", "RX"]]},
            {"run": ids["B_steering"], "series": "main", "contrasts": [["M_Z", "M_X"]]},
        ],
        "families.E1_unconditional.contrasts": [["I", "X"], ["M_Z", "M_X"]],
        "families.E1_unconditional.cube_backends": ["fhrr", "hrr"],
        "families.E1_unconditional.cube_responses": ["correlation", "energy"],
        "families.E2_positive_controls.marginal_leak_eps": [0.005, 0.1],
        "families.E2_positive_controls.correlation_leak_q": [0.02, 0.3],
        "families.E2_positive_controls.cube_backends": ["fhrr"],
        "families.E2_positive_controls.ablation_presets": ["statistics"],
        "families.E2_positive_controls.train_permutation_control": {"kind": "marginal", "effect": 0.1},
        "families.E3_noise.conditional.p": [0.0, 1.0],
        "families.E3_noise.unconditional.noise_types": ["depolarizing", "loss"],
        "families.E4_classical.cube_backends": ["fhrr", "vectron"],
    }, "test configuration")


def test_helpers():
    assert alice_condition("M_Z", 1.0).basis.name == "Z"
    assert alice_condition("RX", np.pi / 3).name == "RX(1.047198)"
    assert alice_condition("CHSH_A1", 0).name == "CHSH_A1"
    assert alice_condition("I", 0).unitary is None or alice_condition("I", 0).name == "I"
    with pytest.raises(ValueError):
        alice_condition("SWAP", 0)
    assert contrast_key(["I", "RX"]) == "I_vs_RX"
    assert resolve_label(("I", "X", "RX(1.047198)"), "RX") == 2
    with pytest.raises(ValueError):
        resolve_label(("RX(1.0)", "RX(2.0)"), "RX")


def test_full_run_on_tiny_data(stored, tmp_path):
    root, ids = stored
    out = tmp_path / "datasets"
    shutil.copytree(root, out)
    exp = DecodingExperiment(small_prereg(ids), output_root=out, save=True, log=None)
    report = exp.run()
    fams = report["families"]
    assert [len(fams[f]["contrasts"]) for f in ("E0_stored", "E1_unconditional", "E2_positive_controls", "E3_noise", "E4_classical")] \
        == [3, 2, 4, 4, 3]
    assert set(report["validity"]) == {"V1", "V2", "V3", "V4", "V5"}
    assert report["decision"]["outcome"] in {"no_signal", "inconclusive", "signal_detected", "unreplicated_signal"}
    assert report["preregistration"]["status"] == "exploratory" and "explor" in report["run_id"]
    primary = report["primary_decoder"]
    e3 = {c["key"]: c for c in fams["E3_noise"]["contrasts"]}
    assert e3["conditional_depolarizing_0"]["evaluations"][primary]["auc"] == 1.0     # V4 territory
    e4 = {c["key"]: c for c in fams["E4_classical"]["contrasts"]}
    assert e4["source_conditional"]["evaluations"][primary]["auc"] > 0.9
    assert {"cube[vectron/correlation]", "counts_llr", "features_lda", "centroid"} <= set(e4["unconditional_lhv"]["evaluations"])
    # Holm families contain only the null tests (no positive controls, no conditional data)
    assert fams["E2_positive_controls"]["holm_primary"] == []
    assert {r["test"] for r in fams["E3_noise"]["holm_primary"]} == {"unconditional_depolarizing_0.3", "unconditional_loss_0.3"}
    assert {r["test"] for r in fams["E4_classical"]["holm_primary"]} == {"unconditional_lhv", "source_bob_only"}
    ctl = next(c for c in fams["E2_positive_controls"]["contrasts"] if "train_permutation_control" in c)
    assert len(ctl["train_permutation_control"]["aucs"]) == 3
    res = Path(exp.results_dir)
    assert (res / "decoding_report.md").read_text(encoding="utf-8").startswith("# Отчёт декодирования")
    assert (res / "figures" / "e1_auc.png").exists() and (res / "figures" / "e2_sensitivity.png").exists()
    assert json.loads((res / "decoding_report.json").read_text(encoding="utf-8"))["run_id"] == exp.run_id
    for fam in ("E1_unconditional", "E3_noise"):
        assert any((res / "scores" / fam).iterdir()) and any((res / "labels" / fam).iterdir())
    assert (Path(exp.raw_dir) / "E1_unconditional" / "I_vs_X" / "test" / "bob_observations.npz").exists()
    assert cli_main(["report", str(res)]) == 0


def test_scores_are_fixed_before_test_labels_are_read(tmp_path):
    prereg = Preregistration.load(PREREG, allow_exploratory=True).quick(4, 4)
    exp = DecodingExperiment(prereg, output_root=tmp_path, save=True, log=None)
    st = RngStreams(31)
    bases = [MeasurementBasis.preset(b) for b in "XYZ"]
    conds = (alice_condition("I", 0), alice_condition("X", 0))
    batch = LocalEngine().generate(build_schedule(250 * 8, conds, bases, st, design="blocks", block_size=250), st)
    ws = WindowSet.from_observation(batch.bob, exp.encoder)
    labels = np.repeat([0, 1], 4)
    seen = {}

    def deferred():
        seen["scores_on_disk"] = (exp.results_dir / "scores" / "T" / "k.npz").exists()
        return labels

    exp.run_contrast("T", "k", Split(ws, labels, ws, deferred), [CountLLRDecoder()], {})
    assert seen == {"scores_on_disk": True}


def test_runs_are_reproducible_and_seed_dependent(stored):
    root, ids = stored
    prereg = small_prereg(ids)

    def aucs(p):
        rep = DecodingExperiment(p, output_root=root, save=False, families=["E1_unconditional"], log=None).run()
        return [ev["auc"] for c in rep["families"]["E1_unconditional"]["contrasts"] for ev in c["evaluations"].values()]

    first = aucs(prereg)
    assert first == aucs(prereg)
    other = prereg.with_overrides({"seeds.main": prereg.data["seeds"]["main"] + 1}, "other seed")
    assert first != aucs(other)


def test_stored_datasets_must_match_the_registered_encoder(stored, tmp_path):
    root, ids = stored
    out = tmp_path / "datasets"
    shutil.copytree(root, out)
    run = ids["B_steering"]
    shutil.rmtree(out / "encoded" / run)
    encode_run(out / "raw" / run, series=["main"], encoder=QuantumVectorEncoder(EncoderConfig(codebook_seed=99)),
               output_root=out / "encoded")
    exp = DecodingExperiment(small_prereg(ids), output_root=out, save=False, families=["E0_stored"], log=None)
    with pytest.raises(RuntimeError, match="encoded with"):
        exp.run()


def test_cli_prereg_and_quick_decode(tmp_path, capsys):
    path = tmp_path / "preregistration.yaml"
    shutil.copy(PREREG, path)
    assert cli_main(["prereg", "status", "--file", str(path)]) == 0
    assert "exploratory" in capsys.readouterr().out
    assert cli_main(["decode", "--prereg", str(path)]) == 2           # not frozen: confirmatory run refused
    assert cli_main(["prereg", "freeze", "--file", str(path)]) == 0
    assert cli_main(["prereg", "freeze", "--file", str(path)]) == 1   # already frozen
    assert cli_main(["decode", "--prereg", str(path), "--quick", "3", "3", "--families", "E4_classical",
                     "--out", str(tmp_path / "out"), "--no-save"]) == 0
    assert "decision: partial_run" in capsys.readouterr().out
