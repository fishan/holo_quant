"""Preregistration file, freezing and the confirmatory / exploratory status."""
import shutil
from pathlib import Path

import pytest
import yaml

from holo_quant.experiments.preregistration import (
    FAMILIES,
    Preregistration,
    PreregistrationError,
    freeze,
    validate,
)

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "preregistration.yaml"


def test_repository_preregistration_is_valid_and_complete():
    data = validate(yaml.safe_load(PREREG.read_text(encoding="utf-8")))
    assert set(data["families"]) == set(FAMILIES)
    assert set(data["validity_checks"]) == {"V1", "V2", "V3", "V4", "V5"}
    assert set(data["decision_rules"]) == {"no_signal", "signal_detected", "unreplicated_signal", "inconclusive"}
    assert data["data"]["engine"] == "causal"
    seeds = set(data["seeds"].values())
    assert len(seeds) == 4 and not seeds & set(range(9001, 9400))   # never the development seeds
    assert data["statistics"]["n_permutations"] >= 1000


def test_freeze_makes_runs_confirmatory_and_detects_changes(tmp_path):
    path = tmp_path / "preregistration.yaml"
    shutil.copy(PREREG, path)
    with pytest.raises(PreregistrationError):
        Preregistration.load(path)                       # not frozen -> no confirmatory run
    assert Preregistration.load(path, allow_exploratory=True).status == "exploratory"
    lock = freeze(path)
    prereg = Preregistration.load(path)
    assert prereg.confirmatory and prereg.sha256 == lock["sha256"]
    with pytest.raises(PreregistrationError):
        freeze(path)                                     # freezing twice is refused
    path.write_text(path.read_text(encoding="utf-8") + "\n# edited after freezing\n", encoding="utf-8")
    with pytest.raises(PreregistrationError):
        Preregistration.load(path)
    changed = Preregistration.load(path, allow_exploratory=True)
    assert changed.status == "exploratory" and "differs" in changed.notes[0]


def test_quick_variant_is_exploratory_with_other_seeds():
    prereg = Preregistration.load(PREREG, allow_exploratory=True)
    quick = prereg.quick(5, 6)
    assert quick.status == "exploratory"
    assert quick.data["data"]["n_train_per_class"] == 5 and quick.data["data"]["n_test_per_class"] == 6
    assert not set(quick.data["seeds"].values()) & set(prereg.data["seeds"].values())
    assert prereg.data["data"]["n_train_per_class"] == 500       # the original is untouched
    assert quick.sha256 != prereg.sha256


@pytest.mark.parametrize("dotted, value", [
    ("decoders.primary.backend", "nope"),
    ("families.E2_positive_controls.marginal_leak_eps", [0.01]),        # V2 refers to 0.005
    ("families.E1_unconditional.cube_backends", ["hrr"]),               # primary missing
    ("statistics.equivalence_delta_auc", 0.7),
    ("decoders.baselines", ["counts_llr", "magic"]),
])
def test_invalid_preregistrations_are_rejected(dotted, value):
    prereg = Preregistration.load(PREREG, allow_exploratory=True)
    with pytest.raises(PreregistrationError):
        prereg.with_overrides({dotted: value}, "invalid")
