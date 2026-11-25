import json

import numpy as np

from _helpers import pauli_measurements
from holo_quant.config import ExperimentConfig, QuantumConfig
from holo_quant.data.storage import batch_digest
from holo_quant.experiments import ExperimentA, ExperimentB, save_result
from holo_quant.experiments.base import digest_batches
from holo_quant.quantum import AliceCondition, LocalEngine, MeasurementBasis, build_schedule
from holo_quant.rng import RngStreams

BASES = [MeasurementBasis.preset(b) for b in "XYZ"]


def _cfg(seed=42, n=12_000):
    return ExperimentConfig(quantum=QuantumConfig(seed=seed, n_pairs=n), pairs_per_noise_point=6_000)


def test_same_seed_gives_bit_identical_datasets():
    a = digest_batches(ExperimentB(_cfg()).run())
    b = digest_batches(ExperimentB(_cfg()).run())
    assert a == b


def test_different_seed_gives_different_datasets():
    a = ExperimentA(_cfg(seed=1)).run().batches["main"]
    b = ExperimentA(_cfg(seed=2)).run().batches["main"]
    assert not np.array_equal(a.bob.outcome, b.bob.outcome)


def test_saved_files_reproducible(tmp_path):
    p1 = save_result(ExperimentA(_cfg()).run(), tmp_path / "r1")
    p2 = save_result(ExperimentA(_cfg()).run(), tmp_path / "r2")
    m1 = json.loads(next((tmp_path / "r1" / "raw").glob("*/manifest.json")).read_text(encoding="utf-8"))
    m2 = json.loads(next((tmp_path / "r2" / "raw").glob("*/manifest.json")).read_text(encoding="utf-8"))
    assert m1["series"] == m2["series"]
    assert p1["raw"] != p2["raw"]


def test_bob_basis_sequence_independent_of_alice_schedule():
    s1, s2 = RngStreams(9), RngStreams(9)
    sched1 = build_schedule(5_000, pauli_measurements(), BASES, s1)
    sched2 = build_schedule(5_000, (AliceCondition("I"),) * 1, BASES, s2)
    assert np.array_equal(sched1.bob_basis, sched2.bob_basis)


def test_batch_digest_detects_changes():
    st = RngStreams(3)
    sched = build_schedule(2_000, pauli_measurements(), BASES, st)
    d1 = batch_digest(LocalEngine().generate(sched, RngStreams(3)))
    d2 = batch_digest(LocalEngine().generate(sched, RngStreams(4)))
    assert d1["bob_observations"] != d2["bob_observations"]
