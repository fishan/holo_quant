"""Stage 4 decoders: Bob-side window sets, baselines, cube decoder, blind scoring."""
import inspect

import numpy as np
import pytest

from holo_quant.analysis.decoders import (
    CentroidDecoder,
    CountLLRDecoder,
    CubeDecoder,
    FeatureLDADecoder,
    WindowSet,
    build_decoders,
    feature_names,
    fit_and_score,
    window_counts,
)
from holo_quant.analysis.metrics import auc_standard_error, roc_auc
from holo_quant.analysis.sensitivity import auc_from_dprime, correlation_leak_dprime, marginal_leak_dprime
from holo_quant.analysis.windows import window_labels
from holo_quant.config import EncoderConfig, HolographicConfig
from holo_quant.data.schemas import LeakageError
from holo_quant.encoding import QuantumVectorEncoder
from holo_quant.encoding.windows import WindowArrays
from holo_quant.experiments.controls import SyntheticCorrelationLeak, SyntheticLeakSource
from holo_quant.quantum import AliceCondition, CausalEngine, LocalEngine, MeasurementBasis, UnitarySpec, build_schedule
from holo_quant.rng import RngStreams

W = 100
DIM = 4096
BASES = [MeasurementBasis.preset(b) for b in "XYZ"]
ENC = QuantumVectorEncoder(EncoderConfig(dimension=DIM, window_size=W, hrr_seq_dim=1024))
HOLO = {"dimension": DIM}
I_X = (AliceCondition("I"), AliceCondition("X", UnitarySpec("X")))


def series(source, seed, n_per_class):
    st = RngStreams(seed)
    batch = source.generate(build_schedule(W * 2 * n_per_class, I_X, BASES, st, design="blocks", block_size=W), st)
    ws = WindowSet.from_observation(batch.bob, ENC)
    return ws, window_labels(batch.truth, ws.window_ids, W), batch


def test_window_counts_and_features_on_a_hand_made_window():
    basis = np.array([[0, 0, 1, 2, 2, 2]])
    outcome = np.array([[0, 1, 1, 0, 0, -1]], dtype=np.int8)
    wa = WindowArrays(np.array([0]), basis, outcome)
    c = window_counts(wa, 3)
    assert c[0].tolist() == [[1, 1, 0], [0, 1, 0], [2, 0, 1]]
    from holo_quant.analysis.decoders import window_features

    f = window_features(wa, 3, lags=2)
    assert len(feature_names("XYZ", 2)) == f.shape[1]
    assert np.allclose(f[0, :3], [0.5, 0.0, 1.0])            # p0 per basis
    assert np.allclose(f[0, 3:6], [0.0, 0.0, 1 / 3])          # no-click fraction
    s = np.array([1, -1, -1, 1, 1, 0.0])
    assert np.isclose(f[0, 6], (s[:-1] * s[1:]).sum() / np.sqrt(5))


def test_window_set_is_built_from_bob_data_only():
    ws, labels, batch = series(LocalEngine(), 11, 3)
    assert len(ws) == 6 and ws.vectors.shape == (6, DIM) and ws.counts.shape == (6, 3, 3)
    assert ws.counts.sum(axis=(1, 2)).tolist() == [W] * 6
    with pytest.raises(LeakageError):
        WindowSet.from_observation(batch, ENC)  # a PairBatch (with hidden layers) is rejected
    sub = ws.take([4, 1])
    assert sub.window_ids.tolist() == [ws.window_ids[4], ws.window_ids[1]]
    assert len(WindowSet.concat([ws, sub])) == 8


def test_scoring_never_receives_labels():
    for cls in (CubeDecoder, CountLLRDecoder, FeatureLDADecoder, CentroidDecoder):
        assert list(inspect.signature(cls.score).parameters) == ["self", "test"]


def test_decoders_need_both_classes_and_fitting():
    ws, labels, _ = series(LocalEngine(), 12, 3)
    with pytest.raises(ValueError):
        CountLLRDecoder().fit(ws, np.zeros(len(ws)))
    with pytest.raises(RuntimeError):
        CountLLRDecoder().score(ws)


def test_fhrr_cube_is_the_centroid_decoder_and_other_backends_differ():
    train, y, _ = series(CausalEngine(), 13, 20)
    test, _, _ = series(CausalEngine(), 14, 10)
    decs = build_decoders(backends=("fhrr", "hrr"), responses=("correlation",), baselines=("centroid",), holographic=HOLO)
    scores = fit_and_score(decs, train, y, test)
    assert np.allclose(scores["cube[fhrr/correlation]"], scores["centroid"], atol=1e-12)
    assert not np.allclose(scores["cube[hrr/correlation]"], scores["centroid"], atol=1e-6)


def test_count_llr_reaches_the_optimal_auc_on_a_marginal_leak():
    eps = 0.03
    src = SyntheticLeakSource.alternating(LocalEngine(), eps, 2)
    train, y_train, _ = series(src, 15, 150)
    test, y_test, _ = series(src, 16, 200)
    auc = roc_auc(CountLLRDecoder().fit(train, y_train).score(test)["counts_llr"], y_test)
    theory = float(auc_from_dprime(marginal_leak_dprime(eps, W)))
    assert abs(auc - theory) < 4 * auc_standard_error(theory, 200, 200)


def test_correlation_leak_is_invisible_to_counts_but_not_to_statistics_or_cubes():
    q = 0.12
    src = SyntheticCorrelationLeak.alternating(LocalEngine(), q, 2)
    train, y_train, _ = series(src, 17, 120)
    test, y_test, _ = series(src, 18, 150)
    decs = build_decoders(backends=("fhrr",), responses=("correlation",), baselines=("counts_llr", "features_lda"),
                          holographic=HOLO, presets=("statistics", "hrr"))
    scores = fit_and_score(decs, train, y_train, test)
    auc = {k: roc_auc(v, y_test) for k, v in scores.items()}
    se0 = auc_standard_error(0.5, 150, 150)
    theory = float(auc_from_dprime(correlation_leak_dprime(q, W)))
    assert abs(auc["counts_llr"] - 0.5) < 4 * se0          # marginals carry nothing
    assert abs(auc["features_lda"] - theory) < 0.08
    assert auc["cube[fhrr/correlation]"] > 0.5 + 4 * se0     # found through the statistics block ...
    assert auc["cube[fhrr/correlation][statistics]"] > 0.5 + 4 * se0
    assert abs(auc["cube[fhrr/correlation][hrr]"] - 0.5) < 4 * se0   # ... the linear HRR code is blind to it


def test_cube_decoder_chunked_training_equals_one_shot_pair():
    train, y, _ = series(CausalEngine(), 19, 12)
    test, _, _ = series(CausalEngine(), 20, 4)
    dec = CubeDecoder(HolographicConfig(dimension=DIM, backend="hrr"), chunk=5).fit(train, y)
    from holo_quant.holographic import CubePair

    pair = CubePair(HolographicConfig(dimension=DIM, backend="hrr")).fit(train.vectors[y == 0], train.vectors[y == 1])
    got = dec.score(test)
    for m in ("correlation", "amplitude", "energy", "distance"):
        assert np.allclose(got[f"cube[hrr/{m}]"], -pair.delta(test.vectors, m))


def test_duplicate_score_names_are_rejected():
    train, y, _ = series(LocalEngine(), 21, 3)
    with pytest.raises(ValueError):
        fit_and_score([CountLLRDecoder(), CountLLRDecoder()], train, y, train)
