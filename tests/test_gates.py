import numpy as np
import pytest

from holo_quant.quantum.gates import FIXED_GATES, UnitarySpec, gate, haar_unitary, rotation, rx, ry, rz
from holo_quant.quantum.linalg import I2, SX, SY, SZ, is_unitary

ATOL = 1e-10
ANGLES = [0.0, 0.3, np.pi / 3, np.pi / 2, 2.0, np.pi, -1.1]


@pytest.mark.parametrize("name", ["I", "X", "Y", "Z", "H"])
def test_fixed_gates_unitary(name):
    assert is_unitary(gate(name))


@pytest.mark.parametrize("fn", [rx, ry, rz])
@pytest.mark.parametrize("theta", ANGLES)
def test_rotations_unitary(fn, theta):
    assert is_unitary(fn(theta))


def test_pauli_algebra():
    for p in (SX, SY, SZ):
        assert np.allclose(p @ p, I2, atol=ATOL)
    assert np.allclose(SX @ SY, 1j * SZ, atol=ATOL)
    assert np.allclose(SY @ SZ, 1j * SX, atol=ATOL)
    assert np.allclose(SZ @ SX, 1j * SY, atol=ATOL)
    h = gate("H")
    assert np.allclose(h @ SZ @ h, SX, atol=ATOL)
    assert np.allclose(h @ SX @ h, SZ, atol=ATOL)


@pytest.mark.parametrize("fn", [rx, ry, rz])
def test_rotation_group_properties(fn):
    a, b = 0.4, 1.3
    assert np.allclose(fn(a) @ fn(b), fn(a + b), atol=ATOL)
    assert np.allclose(fn(2 * np.pi), -I2, atol=ATOL)
    assert np.allclose(fn(4 * np.pi), I2, atol=ATOL)


@pytest.mark.parametrize("gen", [SX, SY, SZ])
@pytest.mark.parametrize("theta", ANGLES)
def test_rotation_equals_matrix_exponential(gen, theta):
    w, v = np.linalg.eigh(gen)
    expm = v @ np.diag(np.exp(-0.5j * theta * w)) @ v.conj().T
    assert np.allclose(rotation(gen, theta), expm, atol=ATOL)


def test_rx_matches_specification_matrix():
    t = 0.9
    expected = np.array([[np.cos(t / 2), -1j * np.sin(t / 2)], [-1j * np.sin(t / 2), np.cos(t / 2)]])
    assert np.allclose(rx(t), expected, atol=ATOL)


def test_vectorised_rotation_matches_scalar():
    thetas = np.array(ANGLES)
    batch = rz(thetas)
    assert batch.shape == (len(thetas), 2, 2)
    for t, m in zip(thetas, batch):
        assert np.allclose(m, rz(t), atol=ATOL)


def test_unitary_spec():
    assert UnitarySpec("x").label == "X"
    assert UnitarySpec("RX", 0.5).label == "RX(0.500000)"
    assert np.allclose(UnitarySpec("RY", 0.5).matrix(), ry(0.5))
    with pytest.raises(ValueError):
        UnitarySpec("CNOT")
    with pytest.raises(ValueError):
        UnitarySpec("X", 0.3)


def test_haar_unitary():
    rng = np.random.default_rng(0)
    us = [haar_unitary(rng) for _ in range(4000)]
    assert all(is_unitary(u) for u in us[:50])
    # E|U_00|^2 = 1/2 for Haar measure on U(2); std of the mean ~ 0.29/sqrt(4000)
    assert abs(np.mean([abs(u[0, 0]) ** 2 for u in us]) - 0.5) < 0.03


def test_fixed_gate_table_is_read_only():
    with pytest.raises(ValueError):
        FIXED_GATES["X"][0, 0] = 5
