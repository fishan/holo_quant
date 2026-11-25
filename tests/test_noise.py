import numpy as np
import pytest

from _helpers import pauli_measurements, random_density_matrix
from holo_quant.analysis.correlations import correlations_by_label
from holo_quant.analysis.validation import compare_with_theory, exact_no_signalling
from holo_quant.config import NoiseConfig, SideNoise
from holo_quant.quantum import AliceCondition, BellSource, LocalEngine, MeasurementBasis, UnitarySpec, build_schedule
from holo_quant.quantum import theory
from holo_quant.quantum.channels import (
    amplitude_damping,
    bit_flip,
    compose,
    dephasing,
    dephasing_to_phase_sigma,
    depolarizing,
    is_cptp,
    phase_sigma_to_dephasing,
)
from holo_quant.quantum.gates import rz
from holo_quant.quantum.linalg import I2, apply_kraus, bloch_vector, conjugate, state_from_bloch
from holo_quant.rng import RngStreams

ATOL = 1e-10
GRID = [0.0, 0.01, 0.05, 0.1, 0.2, 0.3, 1.0]


@pytest.mark.parametrize("p", GRID)
@pytest.mark.parametrize("channel", [depolarizing, dephasing, amplitude_damping, bit_flip])
def test_channels_are_cptp(channel, p):
    assert is_cptp(channel(p))


def test_depolarizing_limits_and_bloch_shrinking():
    rng = np.random.default_rng(0)
    rho = random_density_matrix(rng, 2)
    assert np.allclose(apply_kraus(rho, depolarizing(0.0)), rho, atol=ATOL)
    assert np.allclose(apply_kraus(rho, depolarizing(1.0)), I2 / 2, atol=ATOL)
    for p in GRID:
        assert np.allclose(bloch_vector(apply_kraus(rho, depolarizing(p))), (1 - p) * bloch_vector(rho), atol=ATOL)


def test_dephasing_kills_coherences_only():
    r = np.array([0.6, -0.3, 0.5])
    out = bloch_vector(apply_kraus(state_from_bloch(r), dephasing(0.4)))
    assert np.allclose(out, [0.6 * 0.6, -0.3 * 0.6, 0.5], atol=ATOL)


def test_amplitude_damping_on_excited_state():
    out = apply_kraus(np.diag([0.0, 1.0]).astype(complex), amplitude_damping(0.3))
    assert np.allclose(out, np.diag([0.3, 0.7]), atol=ATOL)


def test_compose_order():
    # amplitude damping then bit flip  !=  bit flip then amplitude damping
    rho = np.diag([0.0, 1.0]).astype(complex)
    a = apply_kraus(rho, compose(amplitude_damping(1.0), bit_flip(1.0)))
    b = apply_kraus(rho, compose(bit_flip(1.0), amplitude_damping(1.0)))
    assert np.allclose(a, np.diag([0, 1])) and np.allclose(b, np.diag([1, 0]))


def test_random_phase_average_equals_dephasing():
    sigma = 0.9
    rng = np.random.default_rng(1)
    plus = 0.5 * np.ones((2, 2), dtype=complex)
    rhos = conjugate(plus, rz(rng.normal(0, sigma, 200_000)))
    avg_x = bloch_vector(rhos.mean(axis=0))[0]
    assert abs(avg_x - np.exp(-sigma**2 / 2)) < 5 * 0.71 / np.sqrt(200_000)
    assert np.isclose(phase_sigma_to_dephasing(dephasing_to_phase_sigma(0.3)), 0.3)


@pytest.mark.parametrize("p", [0.0, 0.1, 0.3, 0.7])
def test_correlations_scale_with_bob_depolarizing(p):
    src = BellSource()
    noise = NoiseConfig.bob_only(depolarizing=p)
    for c, b, e0 in ((pauli_measurements()[0], "X", 1.0), (pauli_measurements()[1], "Y", -1.0)):
        assert np.isclose(theory.correlation(src, noise, c, MeasurementBasis.preset(b)), (1 - p) * e0, atol=ATOL)


def test_detector_flips_scale_correlations():
    noise = NoiseConfig(alice=SideNoise(detector_flip=0.1), bob=SideNoise(detector_flip=0.2))
    e = theory.correlation(BellSource(), noise, pauli_measurements()[2], MeasurementBasis.preset("Z"))
    assert np.isclose(e, (1 - 0.2) * (1 - 0.4), atol=ATOL)


NOISES = [
    NoiseConfig.bob_only(depolarizing=0.3),
    NoiseConfig.bob_only(dephasing=0.5),
    NoiseConfig.bob_only(amplitude_damping=0.4),
    NoiseConfig.bob_only(phase_sigma=1.0),
    NoiseConfig(alice=SideNoise(amplitude_damping=0.6, depolarizing=0.2), bob=SideNoise(dephasing=0.3)),
    NoiseConfig(source_werner=0.25),
]


@pytest.mark.parametrize("noise", NOISES)
def test_noise_preserves_no_signalling_exactly(noise):
    conds = pauli_measurements() + tuple(
        AliceCondition(u.label, u) for u in [UnitarySpec("H"), UnitarySpec("RX", 0.7), UnitarySpec("Y")]
    )
    check = exact_no_signalling(BellSource(), noise, conds, [MeasurementBasis.preset(b) for b in "XYZ"])
    assert check.passed, check.summary


def test_amplitude_damping_changes_bobs_local_state_but_not_dependence_on_alice():
    noise = NoiseConfig.bob_only(amplitude_damping=0.4)
    ref = theory.reference_bob_state(BellSource(), noise)
    assert np.isclose(ref[0, 0].real, 0.7)  # (1 + gamma)/2


def test_per_pair_phase_noise_matches_averaged_theory():
    noise = NoiseConfig.bob_only(phase_sigma=0.8)
    src = BellSource()
    st = RngStreams(3)
    conds = pauli_measurements()
    bases = [MeasurementBasis.preset(b) for b in "XYZ"]
    batch = LocalEngine(src, noise).generate(build_schedule(90_000, conds, bases, st), st)
    corr = correlations_by_label(batch.bob, batch.truth)
    expected = np.array([[theory.correlation(src, noise, c, b) for b in bases] for c in conds])
    check = compare_with_theory("phase", corr["E"], expected, corr["n"], kind="correlation")
    assert check.passed, check.summary
    assert np.isclose(expected[0, 0], np.exp(-0.32), atol=1e-9)
