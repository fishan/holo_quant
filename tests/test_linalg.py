import numpy as np
import pytest

from _helpers import random_density_matrix
from holo_quant.quantum.gates import rz
from holo_quant.quantum.linalg import (
    I2,
    PhysicalityError,
    bloch_vector,
    check_density_matrix,
    correlation_tensor,
    kron2,
    partial_trace,
    so3_from_su2,
    state_from_bloch,
    trace_distance,
)
from holo_quant.quantum.sources import BellSource

ATOL = 1e-10


def test_kron2_matches_numpy_and_broadcasts():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((5, 2, 2)) + 1j * rng.standard_normal((5, 2, 2))
    b = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
    out = kron2(a, b)
    assert out.shape == (5, 4, 4)
    for i in range(5):
        assert np.allclose(out[i], np.kron(a[i], b), atol=ATOL)


def test_partial_trace_of_product_state():
    rng = np.random.default_rng(1)
    ra, rb = random_density_matrix(rng, 2), random_density_matrix(rng, 2)
    rho = np.kron(ra, rb)
    assert np.allclose(partial_trace(rho, keep=0), ra, atol=ATOL)
    assert np.allclose(partial_trace(rho, keep=1), rb, atol=ATOL)


def test_partial_trace_of_bell_state_is_maximally_mixed():
    rho = BellSource("PHI_PLUS").create_pair().rho
    assert np.allclose(partial_trace(rho, 0), I2 / 2, atol=ATOL)
    assert np.allclose(partial_trace(rho, 1), I2 / 2, atol=ATOL)


def test_partial_trace_batch():
    rng = np.random.default_rng(2)
    batch = np.stack([random_density_matrix(rng, 4) for _ in range(6)])
    out = partial_trace(batch, keep=1)
    assert out.shape == (6, 2, 2)
    for i in range(6):
        assert np.allclose(out[i], partial_trace(batch[i], keep=1), atol=ATOL)


def test_check_density_matrix_accepts_valid_and_rejects_invalid():
    rng = np.random.default_rng(3)
    check_density_matrix(random_density_matrix(rng, 4))
    with pytest.raises(PhysicalityError):
        check_density_matrix(np.array([[1, 1], [0, 0]], dtype=complex))        # not Hermitian
    with pytest.raises(PhysicalityError):
        check_density_matrix(np.eye(2, dtype=complex))                          # trace 2
    with pytest.raises(PhysicalityError):
        check_density_matrix(np.diag([1.5, -0.5]).astype(complex))              # negative eigenvalue
    with pytest.raises(PhysicalityError):
        check_density_matrix(np.full((2, 2), np.nan, dtype=complex))


def test_bloch_roundtrip_and_trace_distance():
    r = np.array([0.3, -0.4, 0.5])
    rho = state_from_bloch(r)
    assert np.allclose(bloch_vector(rho), r, atol=ATOL)
    # trace distance between qubit states = |r1 - r2| / 2
    r2 = np.array([0.0, 0.1, -0.2])
    assert np.isclose(trace_distance(rho, state_from_bloch(r2)), np.linalg.norm(r - r2) / 2, atol=ATOL)


def test_so3_from_su2_is_rotation():
    theta = 0.7
    r = so3_from_su2(rz(theta))
    expected = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
    assert np.allclose(r, expected, atol=ATOL)
    assert np.isclose(np.linalg.det(r), 1.0)


def test_correlation_tensor_phi_plus():
    t = correlation_tensor(BellSource("PHI_PLUS").create_pair().rho)
    assert np.allclose(t, np.diag([1.0, -1.0, 1.0]), atol=ATOL)
