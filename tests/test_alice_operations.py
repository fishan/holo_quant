import numpy as np
import pytest

from holo_quant.config import NoiseConfig, SideNoise
from holo_quant.quantum import AliceStation, BellSource, MeasurementBasis, QuantumState, UnitarySpec
from holo_quant.quantum import theory
from holo_quant.quantum.channels import amplitude_damping
from holo_quant.quantum.gates import haar_unitary
from holo_quant.quantum.linalg import I2, partial_trace
from holo_quant.quantum.sources import bell_state_vector

ATOL = 1e-12
SPEC_OPS = [UnitarySpec(n) for n in "IXYZH"] + [UnitarySpec(r, t) for r in ("RX", "RY", "RZ") for t in (0.3, np.pi / 3, 2.5)]


def _fidelity(state: QuantumState, psi: np.ndarray) -> float:
    return float(np.real(psi.conj() @ state.rho @ psi))


def test_alice_acts_as_u_tensor_identity():
    rng = np.random.default_rng(0)
    st = BellSource().create_pair()
    u = haar_unitary(rng)
    out = AliceStation.apply(st, u)
    u4 = np.kron(u, np.eye(2))
    assert np.allclose(out.rho, u4 @ st.rho @ u4.conj().T, atol=ATOL)


def test_pauli_operations_map_bell_states():
    st = BellSource("PHI_PLUS").create_pair()
    assert np.isclose(_fidelity(AliceStation.apply(st, "X"), bell_state_vector("PSI_PLUS")), 1.0)
    assert np.isclose(_fidelity(AliceStation.apply(st, "Z"), bell_state_vector("PHI_MINUS")), 1.0)
    assert np.isclose(_fidelity(AliceStation.apply(st, "Y"), bell_state_vector("PSI_MINUS")), 1.0)


@pytest.mark.parametrize("op", SPEC_OPS, ids=lambda o: o.label)
def test_bob_reduced_state_unchanged_by_specified_operations(op):
    st = BellSource().create_pair()
    assert np.allclose(partial_trace(AliceStation.apply(st, op).rho, 1), I2 / 2, atol=ATOL)


def test_bob_reduced_state_unchanged_by_haar_unitaries_on_mixed_states():
    """No-signalling for ANY local unitary and a general (noisy, non-maximally mixed) state."""
    rng = np.random.default_rng(1)
    st = BellSource("PSI_MINUS", werner_p=0.2).create_pair().apply_local_channel(amplitude_damping(0.35), 1)
    ref = partial_trace(st.rho, 1)
    assert not np.allclose(ref, I2 / 2)  # Bob's state is not trivial here
    for _ in range(200):
        out = AliceStation.apply(st, haar_unitary(rng))
        assert np.allclose(partial_trace(out.rho, 1), ref, atol=ATOL)


def test_joint_correlations_do_change():
    src, noise = BellSource(), NoiseConfig()
    z = MeasurementBasis.preset("Z")
    from holo_quant.quantum.schedule import AliceCondition

    e_i = theory.correlation(src, noise, AliceCondition("I", basis=z), z)
    e_x = theory.correlation(src, noise, AliceCondition("X", UnitarySpec("X"), basis=z), z)
    assert np.isclose(e_i, 1.0) and np.isclose(e_x, -1.0)


def test_measurement_selective_vs_nonselective():
    st = BellSource().create_pair()
    for b in "XYZ":
        basis = MeasurementBasis.preset(b)
        non_sel = AliceStation.measure_nonselective(st, basis)
        assert np.allclose(partial_trace(non_sel.rho, 1), I2 / 2, atol=ATOL)
        p_a, rho_cond = AliceStation.conditional_bob_states(st, basis)
        assert np.allclose(p_a, [0.5, 0.5], atol=ATOL)
        assert not np.allclose(rho_cond[0], rho_cond[1])               # steering: ensembles differ
        assert np.allclose(np.einsum("a,aij->ij", p_a, rho_cond), I2 / 2, atol=ATOL)  # average does not


def test_alice_never_touches_bobs_qubit_in_product_state():
    plus = np.array([1, 1]) / np.sqrt(2)
    psi = np.kron(np.array([1, 0]), plus)
    st = QuantumState.from_statevector(psi)
    rng = np.random.default_rng(2)
    for _ in range(20):
        st = AliceStation.apply(st, haar_unitary(rng))
    assert np.allclose(partial_trace(st.rho, 1), np.outer(plus, plus), atol=ATOL)


def test_alice_rejects_two_qubit_operator():
    with pytest.raises(ValueError):
        AliceStation.unitary_matrix(np.eye(4))
