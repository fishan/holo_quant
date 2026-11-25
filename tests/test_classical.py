import numpy as np
import pytest

from _helpers import pauli_measurements, within_sigma
from holo_quant.analysis.correlations import correlations_by_label
from holo_quant.analysis.validation import statistical_no_signalling
from holo_quant.classical import BlochVectorLHV, InstructionSetLHV
from holo_quant.config import NoiseConfig, SideNoise
from holo_quant.quantum import AliceCondition, MeasurementBasis, UnitarySpec, build_schedule
from holo_quant.rng import RngStreams

BASES = [MeasurementBasis.preset(b) for b in "XYZ"]


@pytest.mark.parametrize("model", [InstructionSetLHV(), BlochVectorLHV()], ids=lambda m: m.name)
def test_lhv_reproduces_bell_state_pauli_correlations(model):
    st = RngStreams(51)
    batch = model.generate(build_schedule(90_000, pauli_measurements(), BASES, st), st)
    corr = correlations_by_label(batch.bob, batch.truth)
    target = np.diag([1.0, -1.0, 1.0])
    for i in range(3):
        for j in range(3):
            assert within_sigma(corr["E"][i, j], target[i, j], int(corr["n"][i, j]), kind="correlation")


@pytest.mark.parametrize("model", [InstructionSetLHV(), BlochVectorLHV()], ids=lambda m: m.name)
def test_lhv_is_non_signalling_with_uniform_marginals(model):
    st = RngStreams(52)
    batch = model.generate(build_schedule(90_000, pauli_measurements(), BASES, st), st)
    assert statistical_no_signalling(batch.bob, batch.truth, alpha=1e-3).passed
    det = batch.bob.outcome >= 0
    assert within_sigma(np.mean(batch.bob.outcome[det] == 0), 0.5, int(det.sum()))


@pytest.mark.parametrize("theta", [0.0, np.pi / 6, np.pi / 4, np.pi / 2, 2.0])
def test_bloch_lhv_correlation_is_linear_in_angle(theta):
    model = BlochVectorLHV()
    cond = AliceCondition("A", basis=MeasurementBasis.xz(theta))
    st = RngStreams(53)
    batch = model.generate(build_schedule(60_000, (cond,), [MeasurementBasis.preset("Z")], st), st)
    corr = correlations_by_label(batch.bob, batch.truth)
    expected = 1 - 2 * theta / np.pi
    assert np.isclose(model.expected_correlation(cond.basis.vector, (0, 0, 1)), expected)
    assert within_sigma(corr["E"][0, 0], expected, int(corr["n"][0, 0]), kind="correlation")


def test_alice_unitary_rotates_lhv_setting():
    # X before a Z measurement flips the answer: E(Z, Z) = -1
    cond = AliceCondition("X_then_Z", UnitarySpec("X"), MeasurementBasis.preset("Z"))
    st = RngStreams(54)
    batch = InstructionSetLHV().generate(build_schedule(5_000, (cond,), [MeasurementBasis.preset("Z")], st), st)
    corr = correlations_by_label(batch.bob, batch.truth)
    assert corr["E"][0, 0] == -1.0


def test_lhv_rejects_quantum_channel_noise():
    with pytest.raises(ValueError):
        BlochVectorLHV(noise=NoiseConfig.bob_only(depolarizing=0.1))
    BlochVectorLHV(noise=NoiseConfig(bob=SideNoise(detector_flip=0.1, loss=0.1)))  # classical noise is fine
