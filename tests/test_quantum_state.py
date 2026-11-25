import numpy as np
import pytest

from _helpers import random_density_matrix
from holo_quant.quantum import MeasurementBasis, QuantumState
from holo_quant.quantum.channels import depolarizing
from holo_quant.quantum.gates import haar_unitary
from holo_quant.quantum.linalg import PhysicalityError, check_density_matrix

ATOL = 1e-10


def test_from_statevector_and_validation():
    st = QuantumState.from_statevector(np.array([1, 0, 0, 1]) / np.sqrt(2))
    assert np.isclose(st.purity(), 1.0)
    with pytest.raises(ValueError):
        QuantumState.from_statevector(np.array([1, 1, 0, 0]))
    with pytest.raises(ValueError):
        QuantumState(np.eye(2) / 2)
    with pytest.raises(PhysicalityError):
        QuantumState(np.diag([1.2, -0.2, 0, 0]))


def test_operations_preserve_physicality():
    rng = np.random.default_rng(10)
    st = QuantumState(random_density_matrix(rng, 4))
    for _ in range(20):
        st = st.apply_local_unitary(haar_unitary(rng), int(rng.integers(0, 2)))
        st = st.apply_local_channel(depolarizing(float(rng.random())), int(rng.integers(0, 2)))
        check_density_matrix(st.rho)


def test_joint_probabilities_normalised():
    rng = np.random.default_rng(11)
    st = QuantumState(random_density_matrix(rng, 4))
    for a in "XYZ":
        for b in "XYZ":
            p = st.joint_probabilities(MeasurementBasis.preset(a), MeasurementBasis.preset(b))
            assert np.all(p >= -ATOL)
            assert np.isclose(p.sum(), 1.0, atol=ATOL)


def test_batched_state_operations():
    rng = np.random.default_rng(12)
    base = QuantumState(random_density_matrix(rng, 4))
    us = np.stack([haar_unitary(rng) for _ in range(7)])
    batch = base.apply_local_unitary(us, 1)
    assert batch.batch_shape == (7,)
    for i in range(7):
        single = base.apply_local_unitary(us[i], 1)
        assert np.allclose(batch.rho[i], single.rho, atol=ATOL)
