"""Tests of the statistical machinery itself (a wrong test would invalidate every conclusion)."""
import numpy as np
import pytest
from scipy import stats as st

from holo_quant.analysis.information import entropy, mutual_information
from holo_quant.analysis.stats import (
    chi2_homogeneity,
    equivalence_margin,
    holm_adjust,
    ks_uniform_pvalue,
    wilson_interval,
)


def test_wilson_interval_known_value():
    lo, hi = wilson_interval(50, 100)
    assert np.isclose(lo, 0.40383, atol=1e-4) and np.isclose(hi, 0.59617, atol=1e-4)


def test_chi2_matches_scipy():
    rng = np.random.default_rng(0)
    table = rng.integers(5, 200, size=(4, 3))
    ours = chi2_homogeneity(table)
    ref = st.chi2_contingency(table, correction=False)
    assert np.isclose(ours.statistic, ref.statistic) and np.isclose(ours.p_value, ref.pvalue)
    assert ours.dof == ref.dof


def test_chi2_degenerate_tables():
    assert chi2_homogeneity([[10, 0], [0, 0]]).p_value == 1.0
    assert chi2_homogeneity([[5, 5]]).dof == 0


def test_holm_adjustment():
    adj = holm_adjust([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02])


def test_chi2_pvalues_are_uniform_under_the_null():
    rng = np.random.default_rng(1)
    pvals = []
    for _ in range(400):
        labels = rng.integers(0, 4, 4_000)
        outcomes = rng.integers(0, 2, 4_000)
        table = np.zeros((4, 2))
        np.add.at(table, (labels, outcomes), 1)
        pvals.append(chi2_homogeneity(table).p_value)
    assert ks_uniform_pvalue(pvals) > 1e-3


def test_wilson_coverage():
    rng = np.random.default_rng(2)
    n, p = 400, 0.3
    k = rng.binomial(n, p, size=4_000)
    lo, hi = wilson_interval(k, n)
    coverage = np.mean((lo <= p) & (p <= hi))
    assert abs(coverage - 0.95) < 3 * np.sqrt(0.95 * 0.05 / 4_000) + 0.01


def test_mutual_information_bias_correction_and_value():
    rng = np.random.default_rng(3)
    x = rng.integers(0, 4, 50_000)
    y = rng.integers(0, 2, 50_000)
    plug_in = mutual_information(x, y, correction=None)
    corrected = mutual_information(x, y)
    assert plug_in > 0 and abs(corrected) < abs(plug_in)
    assert abs(corrected) < 2e-4
    # binary symmetric channel with flip 0.1: I = 1 - H(0.1)
    xb = rng.integers(0, 2, 200_000)
    yb = xb ^ (rng.random(200_000) < 0.1)
    h01 = -(0.1 * np.log2(0.1) + 0.9 * np.log2(0.9))
    assert abs(mutual_information(xb, yb) - (1 - h01)) < 0.01


def test_entropy():
    assert np.isclose(entropy([1, 1, 1, 1]), 2.0)
    assert entropy([0, 0]) == 0.0
    with pytest.raises(ValueError):
        entropy([1, 2], correction="unknown")


def test_equivalence_margin():
    assert np.isclose(equivalence_margin(0.0, 0.01, 0.05), 1.6448536 * 0.01, atol=1e-6)
