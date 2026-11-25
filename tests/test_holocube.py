"""Stage 3: HoloCube memory, the CubePair and its controls (on dedicated test series)."""
import copy

import numpy as np
import pytest

from holo_quant.analysis.metrics import auc_standard_error, roc_auc
from holo_quant.analysis.windows import conditional_observation, window_labels
from holo_quant.config import EncoderConfig, HolographicConfig
from holo_quant.encoding import QuantumVectorEncoder
from holo_quant.experiments.controls import SyntheticLeakSource
from holo_quant.holographic import CubePair, HoloCube
from holo_quant.holographic.vectron import VectronHoloEngine
from holo_quant.quantum import AliceCondition, CausalEngine, LocalEngine, MeasurementBasis, UnitarySpec, build_schedule
from holo_quant.rng import RngStreams

D = 4096
W = 50
BACKENDS = ["fhrr", "hrr", "vectron"]
BASES = [MeasurementBasis.preset(b) for b in "XYZ"]
ENC = QuantumVectorEncoder(EncoderConfig(dimension=D, window_size=W, hrr_seq_dim=1024))
I_X = (AliceCondition("I"), AliceCondition("X", UnitarySpec("X")))
M_Y_Z = (AliceCondition("M_Y", basis=MeasurementBasis.preset("Y")), AliceCondition("M_Z", basis=MeasurementBasis.preset("Z")))


def cfg(backend="fhrr", **kw):
    return HolographicConfig(dimension=D, backend=backend, **kw)


def _cvec(rng, *shape):
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def encoded_series(source, conds, seed, n_windows=240):
    st = RngStreams(seed)
    batch = source.generate(build_schedule(W * n_windows, conds, BASES, st, design="blocks", block_size=W), st)
    enc = ENC.encode_observation(batch.bob)
    return enc.vectors, window_labels(batch.truth, enc.window_ids, W)


def auc_of(pair, vectors, labels):
    auc = roc_auc(-pair.delta(vectors), labels)
    return auc, auc_standard_error(auc, int(labels.sum()), int((1 - labels).sum()))


def fit_eval(config, train, test):
    (xt, yt), (xq, yq) = train, test
    pair = CubePair(config).fit(xt[yt == 0], xt[yt == 1])
    return auc_of(pair, xq, yq)


# ---------------------------------------------------------------------------- memory
def test_untrained_cube_raises():
    with pytest.raises(RuntimeError):
        HoloCube(cfg()).responses(np.ones((1, D)))


def test_fhrr_class_image_is_the_mean_of_normalised_items():
    rng = np.random.default_rng(0)
    x = _cvec(rng, 30, D)
    cube = HoloCube(cfg()).train(x)
    unit = x / np.linalg.norm(x, axis=1, keepdims=True)
    assert np.allclose(cube.prototype(), unit.mean(axis=0))
    assert cube.n_items == 30


def test_unitary_hrr_exact_and_vectron_phase_only_class_images():
    rng = np.random.default_rng(1)
    x = _cvec(rng, 10, D)
    hrr = HoloCube(cfg("hrr", hrr_unitary_keys=True, item_normalization="none")).train(x)
    real = hrr.engine.encode(x)
    assert np.allclose(hrr.prototype(), real.mean(axis=0))
    vec = HoloCube(cfg("vectron", item_normalization="none")).train(x)
    assert np.allclose(vec.prototype(), VectronHoloEngine.whiten(real).mean(axis=0), atol=1e-8)


def test_gaussian_hrr_class_image_is_approximate():
    rng = np.random.default_rng(2)
    x = _cvec(rng, 10, D)
    cube = HoloCube(cfg("hrr", item_normalization="none")).train(x)
    sim = cube.engine.correlate(cube.prototype(), cube.engine.encode(x).mean(axis=0))
    assert 0.55 < sim < 0.85


@pytest.mark.parametrize("decay", [1.0, 0.9])
def test_incremental_training_equals_batch_training(decay):
    rng = np.random.default_rng(3)
    x = _cvec(rng, 20, D)
    a = HoloCube(cfg(decay=decay)).train(x)
    b = HoloCube(cfg(decay=decay)).train(x[:7]).train(x[7:])
    assert np.allclose(a.prototype(), b.prototype())


def test_decay_weights_recent_items():
    rng = np.random.default_rng(4)
    a, b = _cvec(rng, D), _cvec(rng, D)
    cube = HoloCube(cfg(decay=0.5, item_normalization="none")).train(a).train(b)
    assert np.allclose(cube.prototype(), (0.5 * a + b) / 1.5)


def test_response_metrics_and_recall():
    rng = np.random.default_rng(5)
    x = _cvec(rng, 15, D)
    cube = HoloCube(cfg(item_normalization="none")).train(x)
    p = cube.prototype()
    assert np.isclose(cube.response(p, "correlation"), 1.0)
    assert np.isclose(cube.response(p, "distance"), 0.0, atol=1e-9)
    q = _cvec(rng, 6, D)
    amp, energy = cube.responses(q, "amplitude"), cube.responses(q, "energy")
    assert np.allclose(energy, amp**2)
    recalled = cube.recall(q)
    assert np.allclose(np.linalg.norm(recalled, axis=1) ** 2 / np.linalg.norm(q, axis=1) ** 2, energy)
    assert np.array_equal(cube.recall(), p)


def test_save_and_load(tmp_path):
    rng = np.random.default_rng(6)
    cube = HoloCube(cfg("vectron"), "cube_7").train(_cvec(rng, 12, D))
    cube.save(tmp_path / "cube.npz")
    loaded = HoloCube.load(tmp_path / "cube.npz", cfg("vectron"))
    q = _cvec(rng, 4, D)
    assert loaded.cube_id == "cube_7" and np.allclose(loaded.responses(q), cube.responses(q))
    with pytest.raises(ValueError):
        HoloCube.load(tmp_path / "cube.npz", cfg("vectron", key_seed=99))


# ---------------------------------------------------------------------------- pair structure & controls
def test_cubes_share_key_but_not_memory():
    pair = CubePair(cfg())
    assert np.array_equal(pair.cube_0.key, pair.cube_1.key)
    assert not np.array_equal(pair.cube_0.key, CubePair(cfg(key_seed=8)).cube_0.key)
    rng = np.random.default_rng(7)
    pair.cube_0.train(_cvec(rng, 5, D))
    assert not pair.cube_1.is_trained and np.count_nonzero(pair.cube_1.hologram) == 0
    assert not np.shares_memory(pair.cube_0.hologram, pair.cube_1.hologram)


@pytest.mark.parametrize("backend", BACKENDS)
def test_identical_training_data_gives_zero_delta(backend):
    rng = np.random.default_rng(8)
    x = _cvec(rng, 20, D)
    pair = CubePair(cfg(backend)).fit(x, x.copy())
    assert np.all(pair.delta(_cvec(rng, 10, D)) == 0.0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_swapping_the_cubes_flips_the_sign(backend):
    rng = np.random.default_rng(9)
    pair = CubePair(cfg(backend)).fit(_cvec(rng, 20, D), _cvec(rng, 20, D) + 0.5)
    q = _cvec(rng, 10, D)
    assert np.allclose(pair.swapped().delta(q), -pair.delta(q))


def test_soft_probability_and_prediction():
    rng = np.random.default_rng(10)
    pair = CubePair(cfg()).fit(_cvec(rng, 20, D) + 1.0, _cvec(rng, 20, D) - 1.0)
    q = _cvec(rng, 50, D)
    d = pair.delta(q)
    assert np.allclose(pair.probability(q, temperature=0.1), 1 / (1 + np.exp(-d / 0.1)))
    assert np.array_equal(pair.predict(q), (d <= 0).astype(np.int8))


def test_random_queries_give_zero_mean_delta():
    rng = np.random.default_rng(11)
    pair = CubePair(cfg()).fit(_cvec(rng, 50, D) + 0.3, _cvec(rng, 50, D) - 0.3)
    d = pair.delta(_cvec(rng, 2000, D))
    assert abs(d.mean()) < 5 * d.std(ddof=1) / np.sqrt(d.size)


@pytest.mark.parametrize("backend", BACKENDS)
def test_quantum_null_auc_is_chance(backend):
    """Alice's hidden basis choice (steering setting) from Bob's data alone: must be chance level."""
    train, test = encoded_series(CausalEngine(), M_Y_Z, 101), encoded_series(CausalEngine(), M_Y_Z, 102)
    auc, se = fit_eval(cfg(backend), train, test)
    assert abs(auc - 0.5) < 4 * se, (auc, se)


@pytest.mark.parametrize("backend", BACKENDS)
def test_positive_control_synthetic_leak_is_detected(backend):
    leak = SyntheticLeakSource.alternating(LocalEngine(), 0.1, 2)
    auc, _ = fit_eval(cfg(backend), encoded_series(leak, I_X, 103), encoded_series(leak, I_X, 104))
    assert auc > 0.9


def test_sensitivity_grows_with_leak_size():
    aucs = []
    for eps in (0.0, 0.04, 0.12):
        leak = SyntheticLeakSource.alternating(LocalEngine(), eps, 2)
        aucs.append(fit_eval(cfg(), encoded_series(leak, I_X, 105), encoded_series(leak, I_X, 106)))
    (a0, se0), (a1, _), (a2, _) = aucs
    assert abs(a0 - 0.5) < 4 * se0 and a0 < a1 < a2 and a2 > 0.95


def test_label_permutation_control():
    """A SINGLE shuffle is not a valid control when the signal is strong: the residual class
    imbalance between the two random halves still points along the signal. Valid controls:
    (1) the permutation distribution of AUC is centred on 0.5 and the true labels beat it;
    (2) a stratified shuffle (each cube gets equally many windows of each true class) is at chance."""
    leak = SyntheticLeakSource.alternating(LocalEngine(), 0.1, 2)
    (xt, yt), test = encoded_series(leak, I_X, 107), encoded_series(leak, I_X, 108)
    rng = RngStreams(1).get("permutation")
    true_auc, _ = fit_eval(cfg(), (xt, yt), test)
    perm = np.array([fit_eval(cfg(), (xt, rng.permutation(yt)), test)[0] for _ in range(40)])
    assert abs(perm.mean() - 0.5) < 4 * perm.std(ddof=1) / np.sqrt(perm.size)
    assert true_auc > perm.max()

    stratified = np.empty_like(yt)
    for cls in (0, 1):
        idx = rng.permutation(np.flatnonzero(yt == cls))
        stratified[idx[: len(idx) // 2]] = 0
        stratified[idx[len(idx) // 2:]] = 1
    auc, se = fit_eval(cfg(), (xt, stratified), test)
    assert abs(auc - 0.5) < 4 * se


def _steering_windows(seed, conditional):
    """Bob's windows built from events with Alice measuring Z (label 1 of M_Y_Z) or Y (label 0)."""
    st = RngStreams(seed)
    batch = CausalEngine().generate(build_schedule(W * 480, M_Y_Z, BASES, st), st)
    parts, labels = [], []
    groups = [dict(labels=1, alice_outcome=0), dict(labels=1, alice_outcome=1)] if conditional \
        else [dict(labels=0), dict(labels=1)]
    for cls, sel in enumerate(groups):
        enc = ENC.encode_observation(conditional_observation(batch, **sel))
        parts.append(enc.vectors)
        labels.append(np.full(len(enc), cls))
    return np.vstack(parts), np.concatenate(labels)


def test_cubes_separate_conditional_but_not_unconditional_steering_data():
    """With Alice's outcomes (classical side information) the steered ensembles are separable;
    with only her basis choice they are not: exactly what quantum theory predicts."""
    cond = fit_eval(cfg(), _steering_windows(109, True), _steering_windows(110, True))
    uncond = fit_eval(cfg(), _steering_windows(111, False), _steering_windows(112, False))
    assert cond[0] > 0.99
    assert abs(uncond[0] - 0.5) < 4 * uncond[1]


def test_cube_accepts_encoded_batches_and_ablations():
    st = RngStreams(12)
    batch = LocalEngine().generate(build_schedule(W * 40, I_X, BASES, st), st)
    enc = ENC.encode_observation(batch.bob)
    cube = HoloCube(cfg()).train(enc)
    assert cube.n_items == 40
    stats_only = enc.only(["stats"])
    assert np.isfinite(HoloCube(cfg()).train(stats_only).responses(stats_only)).all()
    assert copy.deepcopy(cube).n_items == 40
