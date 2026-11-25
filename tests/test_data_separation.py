"""Leakage guards: what Bob-side code can see, in types, files and imports."""
import ast
import dataclasses
from pathlib import Path

import numpy as np
import pytest

from _helpers import pauli_measurements
from holo_quant.analysis.stats import chi2_homogeneity
from holo_quant.data.schemas import BOB_OBSERVATION_FIELDS, BobObservation, LeakageError
from holo_quant.data.storage import BOB_FILE, load_arrays, load_bob_observation, save_batch
from holo_quant.encoding import require_bob_observation
from holo_quant.quantum import LocalEngine, MeasurementBasis, build_schedule
from holo_quant.rng import RngStreams

PKG = Path(__file__).resolve().parents[1] / "src" / "holo_quant"
BASES = [MeasurementBasis.preset(b) for b in "XYZ"]
FORBIDDEN_NAMES = {"GroundTruth", "AliceRecord", "Diagnostics", "PairBatch", "AliceStation", "SyntheticLeakSource"}
FORBIDDEN_MODULE_PARTS = ("quantum.alice", "quantum.engine", "quantum.theory", "experiments", "analysis", "classical")


def _batch(n=3_000, seed=1):
    st = RngStreams(seed)
    return LocalEngine().generate(build_schedule(n, pauli_measurements(), BASES, st), st)


def _imports(path: Path) -> tuple[set[str], set[str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules, names = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            modules.add(("." * node.level) + (node.module or ""))
            names.update(a.name for a in node.names)
    return modules, names


def test_bob_observation_fields_are_exactly_the_whitelist():
    assert tuple(f.name for f in dataclasses.fields(BobObservation)) == BOB_OBSERVATION_FIELDS


def test_bob_observation_rejects_extra_keys():
    arrays = dict(_batch().bob.to_arrays())
    arrays["alice_outcome"] = np.zeros(len(arrays["outcome"]))
    with pytest.raises(LeakageError):
        BobObservation.from_arrays(arrays)


def test_bob_file_contains_only_whitelisted_keys(tmp_path):
    batch = _batch()
    save_batch(batch, tmp_path)
    assert set(load_arrays(tmp_path / BOB_FILE)) == set(BOB_OBSERVATION_FIELDS)
    loaded = load_bob_observation(tmp_path / BOB_FILE)
    assert np.array_equal(loaded.outcome, batch.bob.outcome)


def test_observation_arrays_are_read_only():
    bob = _batch().bob
    with pytest.raises(ValueError):
        bob.outcome[0] = 1


def test_encoders_accept_only_bob_observations():
    batch = _batch()
    assert require_bob_observation(batch.bob) is batch.bob
    for obj in (batch, batch.truth, batch.diag):
        with pytest.raises(LeakageError):
            require_bob_observation(obj)


@pytest.mark.parametrize("subpackage", ["encoding", "holographic"])
def test_bob_side_packages_do_not_import_hidden_data(subpackage):
    for path in (PKG / subpackage).rglob("*.py"):
        modules, names = _imports(path)
        assert not (names & FORBIDDEN_NAMES), f"{path.name} imports {names & FORBIDDEN_NAMES}"
        for m in modules:
            assert not any(part in m for part in FORBIDDEN_MODULE_PARTS), f"{path.name} imports {m}"


def test_bob_station_does_not_import_alice_or_ground_truth():
    modules, names = _imports(PKG / "quantum" / "bob.py")
    assert not (names & FORBIDDEN_NAMES)
    assert not any("alice" in m or "schemas" in m or "engine" in m for m in modules)


def test_quantum_core_depends_on_numpy_only():
    allowed_third_party = {"numpy"}
    for path in (PKG / "quantum").rglob("*.py"):
        modules, _ = _imports(path)
        for m in modules:
            if m.startswith("."):
                continue
            root = m.split(".")[0]
            if root in {"__future__", "dataclasses", "typing", "math", "hashlib", "abc"}:
                continue
            assert root in allowed_third_party, f"{path.name} imports {m}"


def test_bob_bases_and_order_carry_no_label_information():
    batch = _batch(n=60_000, seed=4)
    table = np.zeros((3, 3))
    np.add.at(table, (batch.truth.label, batch.bob.basis), 1)
    assert chi2_homogeneity(table).p_value > 1e-4
    assert np.array_equal(batch.bob.event_index, np.arange(len(batch)))
