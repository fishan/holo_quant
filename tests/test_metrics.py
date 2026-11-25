import numpy as np
import pytest

from _helpers import pauli_measurements
from holo_quant.analysis.metrics import (
    accuracy,
    auc_standard_error,
    permutation_auc_pvalue,
    roc_auc,
    sensitivity_index,
)
from holo_quant.analysis.windows import conditional_observation, reindexed, window_labels
from holo_quant.quantum import LocalEngine, MeasurementBasis, build_schedule
from holo_quant.rng import RngStreams


def test_roc_auc_basic_cases():
    y = np.array([0, 0, 1, 1])
    assert roc_auc([0.1, 0.2, 0.8, 0.9], y) == 1.0
    assert roc_auc([0.9, 0.8, 0.2, 0.1], y) == 0.0
    assert roc_auc([0.5, 0.5, 0.5, 0.5], y) == 0.5
    with pytest.raises(ValueError):
        roc_auc([1, 2], [1, 1])


def test_roc_auc_matches_pair_counting():
    rng = np.random.default_rng(0)
    s, y = rng.normal(size=200).round(1), rng.integers(0, 2, 200)
    pos, neg = s[y == 1], s[y == 0]
    brute = np.mean((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :]))
    assert np.isclose(roc_auc(s, y), brute)


def test_auc_standard_error_under_the_null():
    rng = np.random.default_rng(1)
    aucs = [roc_auc(rng.normal(size=400), np.repeat([0, 1], 200)) for _ in range(500)]
    assert abs(np.std(aucs) - auc_standard_error(0.5, 200, 200)) < 0.004


def test_other_metrics():
    rng = np.random.default_rng(2)
    assert accuracy([0, 1, 1], [0, 1, 0]) == pytest.approx(2 / 3)
    y = np.repeat([0, 1], 500)
    s = rng.normal(size=1000) + y
    assert abs(sensitivity_index(s, y) - 1.0) < 0.15
    assert permutation_auc_pvalue(s, y, rng, n_perm=200) < 0.01
    assert permutation_auc_pvalue(rng.normal(size=1000), y, rng, n_perm=200) > 0.001


def test_window_labels_and_conditional_views():
    st = RngStreams(3)
    bases = [MeasurementBasis.preset(b) for b in "XYZ"]
    batch = LocalEngine().generate(build_schedule(1_000, pauli_measurements(), bases, st, design="blocks", block_size=100), st)
    labels = window_labels(batch.truth, np.arange(10), 100)
    assert np.array_equal(labels, batch.truth.label[::100])
    assert np.all(window_labels(batch.truth, np.arange(20), 50)[::2] >= 0)
    assert np.all(window_labels(batch.truth, np.array([0]), 150) == -1) or batch.truth.label[0] == batch.truth.label[100]
    cond = conditional_observation(batch, labels=2, alice_outcome=0)
    assert np.array_equal(cond.event_index, np.arange(len(cond)))
    z = cond.basis == 2  # Alice measured Z and got 0 -> Bob's Z outcomes are all 0 (PHI_PLUS)
    assert np.all(cond.outcome[z] == 0)
    assert len(reindexed(batch.bob, np.arange(10, 20))) == 10
