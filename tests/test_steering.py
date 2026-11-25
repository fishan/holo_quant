import numpy as np
import pytest

from _helpers import pauli_measurements
from holo_quant.analysis.correlations import bob_counts_by_label, conditional_bob_counts
from holo_quant.analysis.stats import chi2_homogeneity
from holo_quant.analysis.validation import compare_with_theory, exact_steering
from holo_quant.config import NoiseConfig
from holo_quant.quantum import BellSource, CausalEngine, LocalEngine, MeasurementBasis, build_schedule
from holo_quant.quantum import theory
from holo_quant.quantum.linalg import I2, bloch_vector
from holo_quant.rng import RngStreams

ATOL = 1e-10
BASES = [MeasurementBasis.preset(b) for b in "XYZ"]


def test_phi_plus_steering_ensembles():
    src, noise = BellSource(), NoiseConfig()
    expected = {"Z": [(0, 0, 1), (0, 0, -1)], "X": [(1, 0, 0), (-1, 0, 0)], "Y": [(0, -1, 0), (0, 1, 0)]}
    for name, blochs in expected.items():
        ens = theory.steering_ensemble(src, noise, MeasurementBasis.preset(name))
        assert np.allclose(ens["p_a"], [0.5, 0.5], atol=ATOL)
        for a in (0, 1):
            assert np.allclose(bloch_vector(ens["rho_b_given_a"][a]), blochs[a], atol=ATOL)
        assert np.allclose(ens["average"], I2 / 2, atol=ATOL)


def test_z_and_x_ensembles_differ_but_have_the_same_average():
    src, noise = BellSource(), NoiseConfig()
    ez = theory.steering_ensemble(src, noise, MeasurementBasis.preset("Z"))
    ex = theory.steering_ensemble(src, noise, MeasurementBasis.preset("X"))
    assert not np.allclose(ez["rho_b_given_a"], ex["rho_b_given_a"])
    assert np.allclose(ez["average"], ex["average"], atol=ATOL)
    assert exact_steering(src, noise, BASES).passed


@pytest.mark.parametrize("engine_cls", [LocalEngine, CausalEngine])
@pytest.mark.parametrize("state", ["PHI_PLUS", "PSI_MINUS"])
def test_conditional_frequencies_match_theory(engine_cls, state):
    src, noise = BellSource(state), NoiseConfig()
    conds = pauli_measurements()
    st = RngStreams(31)
    batch = engine_cls(src, noise).generate(build_schedule(90_000, conds, BASES, st), st)
    cc = conditional_bob_counts(batch.bob, batch.truth)
    obs, exp, n = [], [], []
    for l, c in enumerate(conds):
        for j, b in enumerate(BASES):
            p0 = theory.conditional_bob_p0(src, noise, c, b)
            for a in (0, 1):
                tot = cc[l, a, j].sum()
                obs.append(cc[l, a, j, 0] / tot)
                exp.append(p0[a])
                n.append(tot)
    check = compare_with_theory("cond", obs, exp, n, kind="frequency")
    assert check.passed, check.summary


def test_unconditional_vs_conditional_dependence():
    conds = pauli_measurements()
    st = RngStreams(32)
    batch = LocalEngine().generate(build_schedule(90_000, conds, BASES, st), st)
    unc = bob_counts_by_label(batch.bob, batch.truth)
    # unconditional: Bob's outcome distribution does not depend on Alice's basis
    for j in range(3):
        assert chi2_homogeneity(unc[:, j, :]).p_value > 1e-4
    # conditional: when bases match, Bob's outcome is fixed by Alice's (PHI_PLUS: equal for X, Z)
    cc = conditional_bob_counts(batch.bob, batch.truth)
    z = 2  # index of Z in both catalogs (conditions M_X, M_Y, M_Z; bases X, Y, Z)
    assert cc[z, 0, z, 1] == 0 and cc[z, 1, z, 0] == 0
    assert chi2_homogeneity(cc[z, :, z, :]).p_value < 1e-100
