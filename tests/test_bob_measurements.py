import numpy as np
import pytest

from _helpers import within_sigma
from holo_quant.data.schemas import NO_CLICK
from holo_quant.quantum import BellSource, BobStation, DetectorModel, MeasurementBasis
from holo_quant.quantum.linalg import I2
from holo_quant.rng import RngStreams


def test_bob_accepts_only_single_qubit_states():
    with pytest.raises(TypeError):
        BobStation.outcome_probabilities(BellSource().create_pair().rho, MeasurementBasis.preset("Z"))
    with pytest.raises(TypeError):
        BobStation.outcome_probabilities(np.ones(2), MeasurementBasis.preset("Z"))


def test_born_probabilities_for_pure_states():
    z, x, y = (MeasurementBasis.preset(b) for b in "ZXY")
    ket0 = np.diag([1.0, 0.0]).astype(complex)
    plus = 0.5 * np.ones((2, 2), dtype=complex)
    assert np.allclose(BobStation.outcome_probabilities(ket0, z), [1, 0])
    assert np.allclose(BobStation.outcome_probabilities(ket0, x), [0.5, 0.5])
    assert np.allclose(BobStation.outcome_probabilities(plus, x), [1, 0])
    assert np.allclose(BobStation.outcome_probabilities(plus, y), [0.5, 0.5])


def test_maximally_mixed_state_gives_half_in_any_basis():
    rng = np.random.default_rng(0)
    for v in rng.standard_normal((20, 3)):
        p = BobStation.outcome_probabilities(I2 / 2, MeasurementBasis.from_bloch(v, "r"))
        assert np.allclose(p, [0.5, 0.5])


def test_sampling_frequencies():
    bob = BobStation(RngStreams(1))
    n, p0 = 200_000, 0.3
    out = bob.sample(np.tile([p0, 1 - p0], (n, 1)))
    assert within_sigma(np.mean(out == 0), p0, n)


def test_sampling_requires_streams():
    with pytest.raises(RuntimeError):
        BobStation().sample(np.array([[0.5, 0.5]]))


def test_detector_flip_and_loss_rates():
    n = 200_000
    bob = BobStation(RngStreams(2), DetectorModel(flip_prob=0.1, loss_prob=0.2))
    obs = bob.detect(np.zeros(n, dtype=np.int8))
    assert within_sigma(np.mean(obs == NO_CLICK), 0.2, n)
    detected = obs[obs != NO_CLICK]
    assert within_sigma(np.mean(detected == 1), 0.1, len(detected))
    # events with nothing to detect stay -1
    assert np.all(bob.detect(np.full(10, NO_CLICK, dtype=np.int8)) == NO_CLICK)
