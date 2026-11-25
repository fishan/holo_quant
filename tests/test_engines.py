import numpy as np
import pytest

from _helpers import pauli_measurements
from holo_quant.analysis.validation import exact_engine_consistency, statistical_engine_agreement, stream_invariance
from holo_quant.config import NoiseConfig, SideNoise
from holo_quant.data.schemas import NO_CLICK
from holo_quant.quantum import (
    AliceCondition,
    BellSource,
    CausalEngine,
    LocalEngine,
    MeasurementBasis,
    UnitarySpec,
    build_schedule,
    make_engine,
)
from holo_quant.rng import RngStreams

BASES = [MeasurementBasis.preset(b) for b in "XYZ"]
MIXED = pauli_measurements() + (
    AliceCondition("RX_then_Z", UnitarySpec("RX", 0.7), MeasurementBasis.preset("Z")),
    AliceCondition("H_only", UnitarySpec("H")),
    AliceCondition("tilted", basis=MeasurementBasis.xz(0.4)),
)
NOISY = NoiseConfig(alice=SideNoise(amplitude_damping=0.3, loss=0.1), bob=SideNoise(depolarizing=0.1, detector_flip=0.05, loss=0.2))


@pytest.mark.parametrize("engine_cls", [LocalEngine, CausalEngine])
@pytest.mark.parametrize("noise", [NoiseConfig(), NOISY])
def test_exact_consistency_of_probability_tables(engine_cls, noise):
    st = RngStreams(1)
    batch = engine_cls(BellSource(), noise).generate(build_schedule(20_000, MIXED, BASES, st), st)
    assert exact_engine_consistency(batch).passed


@pytest.mark.parametrize("noise", [NoiseConfig(), NOISY])
def test_local_and_causal_engines_sample_the_same_joint_law(noise):
    s1, s2 = RngStreams(10).child("a"), RngStreams(10).child("b")  # independent series
    b1 = LocalEngine(BellSource(), noise).generate(build_schedule(120_000, MIXED, BASES, s1), s1)
    b2 = CausalEngine(BellSource(), noise).generate(build_schedule(120_000, MIXED, BASES, s2), s2)
    check = statistical_engine_agreement(b1, b2, alpha=1e-3)
    assert check.passed, check.summary


def test_local_engine_bob_bits_independent_of_everything_alice_does():
    """Strong structural no-signalling: same seed, different Alice behaviour -> identical Bob bits."""
    st = RngStreams(5)
    sched = build_schedule(30_000, MIXED, BASES, st)
    ref = LocalEngine().generate(sched, RngStreams(5))
    for cond in MIXED:
        other = LocalEngine().generate(sched.with_single_condition(cond), RngStreams(5))
        assert stream_invariance(ref.bob, other.bob).passed, cond.name


def test_causal_engine_bob_bits_change_when_alice_measures():
    st = RngStreams(6)
    sched = build_schedule(30_000, MIXED, BASES, st)
    a = CausalEngine().generate(sched.with_single_condition(AliceCondition("I")), RngStreams(6))
    b = CausalEngine().generate(sched.with_single_condition(AliceCondition("H", UnitarySpec("H"))), RngStreams(6))
    c = CausalEngine().generate(sched.with_single_condition(pauli_measurements()[2]), RngStreams(6))
    assert stream_invariance(a.bob, b.bob).passed           # unitaries only: identical
    assert not stream_invariance(a.bob, c.bob).passed       # measurement: different bits, same law


def test_batch_structure():
    st = RngStreams(7)
    sched = build_schedule(9_000, MIXED, BASES, st)
    batch = make_engine("local", noise=NOISY).generate(sched, st, series_id="s")
    assert len(batch) == 9_000
    assert np.array_equal(batch.bob.event_index, np.arange(9_000))
    assert set(np.unique(batch.bob.outcome)) <= {NO_CLICK, 0, 1}
    not_measured = ~batch.truth.alice.measured
    assert np.all(batch.truth.alice.outcome[not_measured] == -1)
    assert np.all(np.isnan(batch.diag.p_joint[not_measured]))
    assert batch.truth.series_id == "s"
    assert not batch.synthetic_leak


def test_chunking_does_not_change_results():
    noise = NoiseConfig.bob_only(phase_sigma=0.5)
    sched = build_schedule(10_000, MIXED, BASES, RngStreams(8))
    a = LocalEngine(noise=noise, chunk_size=64).generate(sched, RngStreams(8))
    b = LocalEngine(noise=noise, chunk_size=65_536).generate(sched, RngStreams(8))
    assert np.array_equal(a.bob.outcome, b.bob.outcome)
    assert np.allclose(a.diag.p_bob, b.diag.p_bob, atol=1e-14)


def test_unknown_engine():
    with pytest.raises(ValueError):
        make_engine("magic")
