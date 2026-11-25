import numpy as np
import pytest

from holo_quant.quantum.bases import MeasurementBasis, get_projectors, get_unitary
from holo_quant.quantum.linalg import I2, SX, SY, SZ, dagger, is_unitary

ATOL = 1e-10


def _random_bases(n=20):
    rng = np.random.default_rng(4)
    out = [MeasurementBasis.preset(b) for b in "XYZ"]
    out += [MeasurementBasis.from_bloch(v, f"r{i}") for i, v in enumerate(rng.standard_normal((n, 3)))]
    out += [MeasurementBasis.from_bloch((0, 0, -1), "-Z"), MeasurementBasis.xz(np.pi / 4)]
    return out


@pytest.mark.parametrize("basis", _random_bases(), ids=lambda b: b.name)
def test_projector_algebra(basis):
    p0, p1 = basis.projectors()
    assert np.allclose(p0 + p1, I2, atol=ATOL)
    assert np.allclose(p0 @ p0, p0, atol=ATOL)
    assert np.allclose(p1 @ p1, p1, atol=ATOL)
    assert np.allclose(p0 @ p1, 0, atol=ATOL)
    assert np.allclose(p0, dagger(p0), atol=ATOL)
    assert np.isclose(np.trace(p0).real, 1.0)  # rank one


@pytest.mark.parametrize("basis", _random_bases(), ids=lambda b: b.name)
def test_eigenstates_and_rotation_to_z(basis):
    obs = basis.observable()
    psi0, psi1 = basis.eigenstates()
    assert np.allclose(obs @ psi0, psi0, atol=ATOL)
    assert np.allclose(obs @ psi1, -psi1, atol=ATOL)
    u = basis.rotation_to_z()
    assert is_unitary(u)
    assert np.allclose(u @ obs @ dagger(u), SZ, atol=ATOL)


def test_presets_are_pauli_eigenprojectors():
    for name, pauli in zip("XYZ", (SX, SY, SZ)):
        p0, p1 = get_projectors(name)
        assert np.allclose(pauli @ p0, p0, atol=ATOL)
        assert np.allclose(pauli @ p1, -p1, atol=ATOL)
    plus = np.array([1, 1]) / np.sqrt(2)
    assert np.allclose(get_projectors("X")[0], np.outer(plus, plus), atol=ATOL)
    assert is_unitary(get_unitary("Y"))


def test_xz_direction():
    b = MeasurementBasis.xz(0.3)
    assert np.allclose(b.vector, [np.sin(0.3), 0, np.cos(0.3)])


def test_invalid_basis():
    with pytest.raises(ValueError):
        MeasurementBasis("bad", (1.0, 1.0, 0.0))
    with pytest.raises(ValueError):
        MeasurementBasis.preset("W")
