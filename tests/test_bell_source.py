import numpy as np
import pytest

from holo_quant.quantum.linalg import correlation_tensor, partial_trace, purity
from holo_quant.quantum.sources import BELL_STATE_VECTORS, BellSource

ATOL = 1e-10
EXPECTED_TENSORS = {
    "PHI_PLUS": np.diag([1.0, -1.0, 1.0]),
    "PHI_MINUS": np.diag([-1.0, 1.0, 1.0]),
    "PSI_PLUS": np.diag([1.0, 1.0, -1.0]),
    "PSI_MINUS": np.diag([-1.0, -1.0, -1.0]),
}


def test_bell_states_orthonormal():
    vs = np.array(list(BELL_STATE_VECTORS.values()))
    assert np.allclose(vs.conj() @ vs.T, np.eye(4), atol=ATOL)


@pytest.mark.parametrize("name", list(BELL_STATE_VECTORS))
def test_bell_state_properties(name):
    rho = BellSource(name).create_pair().rho
    assert np.isclose(purity(rho), 1.0, atol=ATOL)
    # maximally entangled: both reduced states are maximally mixed (purity 1/2)
    assert np.isclose(purity(partial_trace(rho, 0)), 0.5, atol=ATOL)
    assert np.isclose(purity(partial_trace(rho, 1)), 0.5, atol=ATOL)
    assert np.allclose(correlation_tensor(rho), EXPECTED_TENSORS[name], atol=ATOL)


def test_phi_plus_vector_matches_specification():
    assert np.allclose(BellSource().state_vector(), np.array([1, 0, 0, 1]) / np.sqrt(2))


@pytest.mark.parametrize("p", [0.0, 0.2, 0.5, 1.0])
def test_werner_source_scales_correlations(p):
    rho = BellSource("PHI_PLUS", werner_p=p).create_pair().rho
    assert np.allclose(correlation_tensor(rho), (1 - p) * EXPECTED_TENSORS["PHI_PLUS"], atol=ATOL)


def test_batch_and_errors():
    batch = BellSource().create_batch(5)
    assert batch.batch_shape == (5,)
    with pytest.raises(ValueError):
        BellSource("GHZ")
    with pytest.raises(ValueError):
        BellSource(werner_p=1.5)
    with pytest.raises(ValueError):
        BellSource(werner_p=0.1).state_vector()
