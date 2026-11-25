"""Stage 4 statistics: permutation tests, equivalence, Holm, sensitivity, correlation-leak control."""
import numpy as np
import pytest

from holo_quant.analysis.evaluation import (
    evaluate_scores,
    holm_table,
    null_auc_se,
    permutation_auc_null,
    train_permutation_null,
    two_sided_pvalue,
)
from holo_quant.analysis.metrics import roc_auc
from holo_quant.analysis.sensitivity import (
    auc_from_dprime,
    conditional_dprime,
    dprime_from_auc,
    fit_slope,
    marginal_leak_dprime,
    min_detectable_effect,
)
from holo_quant.data.schemas import NO_CLICK
from holo_quant.experiments.controls import SyntheticCorrelationLeak, persistence_chain
from holo_quant.quantum import AliceCondition, LocalEngine, MeasurementBasis, UnitarySpec, build_schedule
from holo_quant.quantum.engine import make_engine
from holo_quant.quantum.sources import BellSource
from holo_quant.config import NoiseConfig, SideNoise
from holo_quant.rng import RngStreams
from holo_quant.analysis.stats import ks_uniform_pvalue


def test_permutation_null_matches_the_analytic_null_spread():
    rng = np.random.default_rng(0)
    s, y = rng.normal(size=300), np.repeat([0, 1], 150)
    null = permutation_auc_null(s, y, rng, 4000)
    assert abs(null.mean() - 0.5) < 0.003
    assert abs(null.std() - null_auc_se(150, 150)) < 0.003


def test_permutation_pvalues_are_calibrated_under_the_null():
    rng = np.random.default_rng(1)
    y = np.repeat([0, 1], 40)
    ps = [two_sided_pvalue(roc_auc(s := rng.normal(size=80), y), permutation_auc_null(s, y, rng, 300)) for _ in range(300)]
    assert ks_uniform_pvalue(ps) > 0.001
    assert np.mean(np.array(ps) < 0.05) < 0.1


def test_evaluate_scores_signal_vs_null():
    rng = np.random.default_rng(2)
    y = np.repeat([0, 1], 2000)
    strong = evaluate_scores("s", rng.normal(size=4000) + 0.8 * y - 0.4, y, rng, n_perm=1000, window_size=250, equivalence_delta=0.05)
    assert strong.auc > 0.66 and strong.p_perm < 0.002 and not strong.equivalent_to_chance
    assert strong.accuracy > 0.6 and strong.mi_decision_bits > 0.02 and strong.d_prime > 0.6
    assert np.isclose(strong.mi_decision_bits_per_pair, strong.mi_decision_bits / 250)
    null = evaluate_scores("n", rng.normal(size=4000), y, rng, n_perm=1000, window_size=250, equivalence_delta=0.05)
    assert null.equivalent_to_chance and null.p_perm > 0.001
    assert null.auc_ci95[0] < 0.5 < null.auc_ci95[1] or abs(null.auc - 0.5) < 4 * null.auc_null_se
    with pytest.raises(ValueError):
        evaluate_scores("x", [1.0, 2.0], [0, 1, 1], rng, n_perm=10, window_size=1, equivalence_delta=0.1)


def test_holm_table():
    rows = holm_table([("a", 0.001), ("b", 0.02), ("c", 0.5)], alpha=0.01)
    assert [r["p_holm"] for r in rows] == pytest.approx([0.003, 0.04, 0.5])
    assert [r["rejected"] for r in rows] == [True, False, False]
    assert holm_table([], 0.01) == []


class _MeanDiff:
    """Minimal decoder on 1-D 'features': score = x - midpoint of the class means."""

    def fit(self, train, labels):
        y = np.asarray(labels)
        self.mid = (train[y == 0].mean() + train[y == 1].mean()) / 2
        self.sign = np.sign(train[y == 1].mean() - train[y == 0].mean())
        return self

    def score(self, test):
        return {"m": self.sign * (test - self.mid)}


def test_train_permutation_null_is_centred_even_for_a_strong_signal():
    rng = np.random.default_rng(3)
    y_tr, y_te = np.repeat([0, 1], 200), np.repeat([0, 1], 200)
    x_tr, x_te = rng.normal(size=400) + 1.5 * y_tr, rng.normal(size=400) + 1.5 * y_te
    true_auc = roc_auc(_MeanDiff().fit(x_tr, y_tr).score(x_te)["m"], y_te)
    null = train_permutation_null(_MeanDiff, "m", x_tr, y_tr, x_te, y_te, rng, 60)
    assert true_auc > 0.8
    assert abs(null["mean"] - 0.5) < 3 * null["sd"] / np.sqrt(60) + 0.02
    assert null["sd"] > 0.1      # a single shuffle can land far from 0.5: only the distribution is a control
    # a 1-D decoder can only flip its sign under permuted training labels: AUC or 1 - AUC
    assert set(np.round(null["aucs"], 9)) <= {round(true_auc, 9), round(1 - true_auc, 9)}


def test_dprime_auc_inverse_and_optimal_marginal_slope():
    d = np.array([0.0, 0.3, 1.0, 2.0])
    assert np.allclose(dprime_from_auc(auc_from_dprime(d)), d, atol=1e-9)
    rng = np.random.default_rng(4)
    eps, w = 0.02, 250
    n0 = rng.binomial(w, 0.5 + eps, 20000)
    n1 = rng.binomial(w, 0.5 - eps, 20000)
    auc = roc_auc(np.concatenate([n0, n1]) * -1.0, np.repeat([0, 1], 20000))
    assert abs(auc - auc_from_dprime(marginal_leak_dprime(eps, w))) < 0.006


def test_fit_slope_and_minimal_detectable_effect():
    k = 60.0
    effects = np.array([0.002, 0.005, 0.01, 0.05])
    aucs = auc_from_dprime(k * effects)
    fit = fit_slope(effects, aucs, np.full(4, 0.01))
    assert fit["k"] == pytest.approx(k, rel=1e-6) and fit["n_points"] == 3   # AUC(0.05) > 0.95 is excluded
    n = np.array([10, 100, 1000, 10000])
    e = min_detectable_effect(k, n, alpha=0.01, power=0.8)
    assert np.all(np.diff(e) < 0)
    assert e[-2] / e[-1] == pytest.approx(np.sqrt(10), rel=0.02)    # 1 / sqrt(N) scaling
    assert np.all(np.isinf(min_detectable_effect(None, n)))
    assert np.isinf(conditional_dprime(0.0, 250)) and conditional_dprime(1.0, 250) == 0.0


def test_persistence_chain_matches_the_sequential_definition():
    rng = np.random.default_rng(5)

    def slow(b, q, u):
        y = b.copy()
        for t in range(1, len(b)):
            if u[t] < abs(q[t]):
                y[t] = y[t - 1] if q[t] > 0 else 1 - y[t - 1]
        return y

    for _ in range(30):
        m = 150
        b, q, u = rng.integers(0, 2, m), rng.uniform(-1, 1, m), rng.random(m)
        assert np.array_equal(slow(b, q, u), persistence_chain(b, q, u))
    n = 200_000
    y = persistence_chain(rng.integers(0, 2, n), np.full(n, -0.4), rng.random(n))
    assert abs(y.mean() - 0.5) < 0.005 and abs((y[1:] == y[:-1]).mean() - 0.3) < 0.005


def test_correlation_leak_keeps_bob_marginals_and_losses():
    bases = [MeasurementBasis.preset(b) for b in "XYZ"]
    conds = (AliceCondition("I"), AliceCondition("X", UnitarySpec("X")))
    engine = make_engine("local", BellSource("PHI_PLUS"), NoiseConfig(bob=SideNoise(loss=0.2)))
    st = RngStreams(6)
    batch = SyntheticCorrelationLeak.alternating(engine, 0.5, 2).generate(
        build_schedule(60_000, conds, bases, st, design="blocks", block_size=100), st)
    base = engine.generate(build_schedule(60_000, conds, bases, RngStreams(6), design="blocks", block_size=100), RngStreams(6))
    assert batch.synthetic_leak
    assert np.array_equal(batch.bob.outcome == NO_CLICK, base.bob.outcome == NO_CLICK)
    clicked = batch.bob.outcome != NO_CLICK
    for lab, expected in ((0, 0.75), (1, 0.25)):
        out = batch.bob.outcome[clicked & (batch.truth.label == lab)]
        assert abs(out.mean() - 0.5) < 0.015
        assert abs((out[1:] == out[:-1]).mean() - expected) < 0.02
    with pytest.raises(ValueError):
        SyntheticCorrelationLeak(LocalEngine(), [1.5])
