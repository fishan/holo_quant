"""Stage 2: encoding of Bob's windows into 16384-dim vectors."""
from dataclasses import replace

import numpy as np
import pytest
from scipy import stats as st

from _helpers import pauli_measurements
from holo_quant.analysis.stats import holm_adjust
from holo_quant.config import EncoderConfig
from holo_quant.data.schemas import NO_CLICK, BobObservation, LeakageError
from holo_quant.encoding import QuantumVectorEncoder, split_windows, window_arrays_from_observation
from holo_quant.encoding.hrr_encoder import (
    bag_vectors,
    event_channels,
    probe_position,
    sequence_vectors,
    sequence_vectors_naive,
)
from holo_quant.experiments.controls import SyntheticLeakSource
from holo_quant.quantum import AliceCondition, CausalEngine, LocalEngine, MeasurementBasis, UnitarySpec, build_schedule
from holo_quant.rng import RngStreams

SMALL = EncoderConfig(dimension=4096, window_size=32, hrr_seq_dim=1024, dtype="complex128")
BASES = [MeasurementBasis.preset(b) for b in "XYZ"]


def synthetic_bob(n_events, seed=0, catalog=("X", "Y", "Z"), loss=0.0, p0=0.5):
    rng = np.random.default_rng(seed)
    basis = rng.integers(0, len(catalog), n_events)
    outcome = (rng.random(n_events) >= p0).astype(np.int8)
    if loss:
        outcome[rng.random(n_events) < loss] = NO_CLICK
    return BobObservation(np.arange(n_events), basis, outcome, catalog)


# ---------------------------------------------------------------------------- layout & config
def test_default_layout_fills_exactly_16384():
    enc = QuantumVectorEncoder()
    sizes = {n: enc.layout.size(n) for n in enc.layout.names}
    assert sizes == {"raw": 2250, "centered": 750, "stats": 16, "basis_hist": 9, "spectrum": 378,
                     "phase": 378, "hrr_seq": 8192, "hrr_bag": 4411}
    start = 0
    for name in enc.layout.names:
        assert enc.layout.slices[name].start == start
        start = enc.layout.slices[name].stop
    assert start == 16_384 == enc.dimension


@pytest.mark.parametrize("preset, names", [
    ("hrr", ("hrr_seq", "hrr_bag")),
    ("fft", ("centered", "spectrum", "phase", "pad")),
    ("statistics", ("stats", "basis_hist", "pad")),
])
def test_presets(preset, names):
    enc = QuantumVectorEncoder(EncoderConfig.preset(preset))
    assert enc.layout.names == names
    assert sum(enc.layout.size(n) for n in names) == 16_384
    if preset == "hrr":
        assert enc.layout.size("hrr_bag") == 8192


def test_invalid_configurations():
    with pytest.raises(ValueError):
        QuantumVectorEncoder(EncoderConfig(window_size=1000))  # blocks do not fit into 16384
    with pytest.raises(ValueError):
        EncoderConfig(blocks=("raw", "magic"))
    with pytest.raises(ValueError):
        EncoderConfig(window_size=32, autocorr_lags=40)
    with pytest.raises(ValueError):
        EncoderConfig(window_size=300, hrr_seq_dim=256)


# ---------------------------------------------------------------------------- windows
def test_shapes_ids_and_incomplete_windows():
    enc = QuantumVectorEncoder()
    eb = enc.encode_observation(synthetic_bob(2_600))
    assert eb.vectors.shape == (10, 16_384) and eb.vectors.dtype == np.complex64
    assert np.array_equal(eb.window_ids, np.arange(10))


def test_explicit_windows_equal_whole_record():
    bob = synthetic_bob(320)
    enc = QuantumVectorEncoder(SMALL)
    a = enc.encode_observation(bob)
    b = enc.encode(split_windows(bob, 32))
    assert np.array_equal(a.vectors, b.vectors) and np.array_equal(a.window_ids, b.window_ids)


def test_windows_must_be_protocol_aligned():
    bob = synthetic_bob(320)
    with pytest.raises(ValueError):
        QuantumVectorEncoder(SMALL).encode([bob.select(np.arange(5, 37))])


def test_bases_are_mapped_by_name():
    bob = synthetic_bob(320)
    perm_catalog = ("Z", "X", "Y")
    to_perm = np.array([1, 2, 0])  # X->1, Y->2, Z->0 in the permuted catalog
    bob2 = BobObservation(bob.event_index, to_perm[bob.basis], bob.outcome, perm_catalog)
    enc = QuantumVectorEncoder(SMALL)
    assert np.array_equal(enc.encode_observation(bob).vectors, enc.encode_observation(bob2).vectors)
    with pytest.raises(ValueError):
        enc.encode_observation(synthetic_bob(64, catalog=("X", "Y", "W")))


# ---------------------------------------------------------------------------- determinism
def test_deterministic_and_codebook_seed_only_affects_hrr_blocks():
    bob = synthetic_bob(320)
    a = QuantumVectorEncoder(SMALL).encode_observation(bob)
    b = QuantumVectorEncoder(SMALL).encode_observation(bob)
    c = QuantumVectorEncoder(replace(SMALL, codebook_seed=2)).encode_observation(bob)
    assert np.array_equal(a.vectors, b.vectors) and a.encoder_hash == b.encoder_hash
    assert a.encoder_hash != c.encoder_hash
    for name in a.blocks:
        same = np.array_equal(a.block(name), c.block(name))
        assert same == (not name.startswith("hrr")), name


# ---------------------------------------------------------------------------- block contents
def test_raw_block_is_complete_one_hot_record():
    bob = synthetic_bob(320, loss=0.2)
    enc = QuantumVectorEncoder(SMALL)
    wa = window_arrays_from_observation(bob, 32, enc.catalog)
    raw = enc.encode_raw(wa).reshape(wa.n_windows, 9, 32)
    assert np.allclose(raw.sum(axis=1), 1.0)
    cat = np.where(wa.outcome == NO_CLICK, 2, wa.outcome)
    assert np.array_equal(raw.argmax(axis=1), wa.basis * 3 + cat)


def test_centered_spectrum_and_phase_recompose_the_fft():
    bob = synthetic_bob(640)
    enc = QuantumVectorEncoder(SMALL)
    wa = window_arrays_from_observation(bob, 32, enc.catalog)
    x = enc.encode_centered(wa)
    assert np.allclose(x.sum(axis=-1), 0.0, atol=1e-12)
    amp, phasor = enc.encode_spectrum(wa)
    assert np.allclose(amp * phasor, np.fft.rfft(x, axis=-1, norm="ortho"), atol=1e-12)
    assert np.all(phasor[..., 0] == 0)  # DC of a centred channel vanishes: phase undefined -> 0
    assert np.allclose(np.abs(phasor[amp > 1e-9]), 1.0)


def test_statistics_on_a_handcrafted_window():
    cfg = EncoderConfig(dimension=64, window_size=8, autocorr_lags=2, blocks=("stats",), dtype="complex128")
    enc = QuantumVectorEncoder(cfg)
    outcomes = np.array([0, 0, 1, 1, 0, 1, 0, 0], dtype=np.int8)  # signs + + - - + - + +
    bob = BobObservation(np.arange(8), np.full(8, 2), outcomes, ("X", "Y", "Z"))
    stats = dict(zip(enc.stat_names, enc.encode_statistics(window_arrays_from_observation(bob, 8, enc.catalog))[0]))
    mu, var = 2 * 5 * 3 / 8 + 1, 2 * 5 * 3 * (30 - 8) / (64 * 7)
    expected = {
        "z[X]": 0.0, "z[Y]": 0.0, "z[Z]": 2 / np.sqrt(8), "z_all": 2 / np.sqrt(8),
        "autocorr[1]": -1 / np.sqrt(7), "autocorr[2]": -2 / np.sqrt(6),
        "runs_z": (5 - mu) / np.sqrt(var),
        "no_click_frac[X]": 0.0, "no_click_frac[Y]": 0.0, "no_click_frac[Z]": 0.0,
    }
    for name, value in expected.items():
        assert np.isclose(stats[name], value), name


def test_basis_histogram():
    bob = synthetic_bob(320, loss=0.1)
    enc = QuantumVectorEncoder(SMALL)
    wa = window_arrays_from_observation(bob, 32, enc.catalog)
    hist = enc.encode_basis_hist(wa)
    assert np.allclose(hist.sum(axis=1), 1.0)
    assert np.isclose(hist[0].reshape(3, 3)[:, 2].sum(), np.mean(wa.outcome[0] == NO_CLICK))


# ---------------------------------------------------------------------------- holographic blocks
def test_hrr_sequence_fft_equals_explicit_rolls():
    bob = synthetic_bob(96, loss=0.2)
    enc = QuantumVectorEncoder(SMALL)
    wa = window_arrays_from_observation(bob, 32, enc.catalog)
    fast = sequence_vectors(wa.basis, wa.outcome, enc.seq_codebook)
    slow = sequence_vectors_naive(wa.basis, wa.outcome, enc.seq_codebook)
    assert np.allclose(fast, slow, atol=1e-9)


def test_hrr_bag_is_the_sum_of_keyed_sign_sums():
    bob = synthetic_bob(96, loss=0.2)
    enc = QuantumVectorEncoder(SMALL)
    wa = window_arrays_from_observation(bob, 32, enc.catalog)
    sig, nc = event_channels(wa.basis, wa.outcome, 3)
    expected = sig.sum(-1) @ enc.bag_codebook.basis_keys + nc.sum(-1) @ enc.bag_codebook.noclick_keys
    assert np.allclose(bag_vectors(wa.basis, wa.outcome, enc.bag_codebook), expected)


def test_hrr_sequence_code_is_invertible():
    """The holographic block stores the whole ordered record: probing recovers every event."""
    bob = synthetic_bob(1_000, seed=3)
    enc = QuantumVectorEncoder()
    wa = window_arrays_from_observation(bob, 250, enc.catalog)
    seq = enc.encode_hrr_sequence(wa)
    for i in range(wa.n_windows):
        probes = np.array([[probe_position(seq[i], enc.seq_codebook, b, t) for b in range(3)] for t in range(250)])
        basis_hat = np.abs(probes).argmax(axis=1)
        sign_hat = np.sign(probes[np.arange(250), basis_hat])
        assert np.array_equal(basis_hat, wa.basis[i])
        assert np.array_equal(sign_hat, 1 - 2 * wa.outcome[i])


def test_codebook_keys_are_unit_phasors_and_quasi_orthogonal():
    cb = QuantumVectorEncoder().seq_codebook
    keys = np.vstack([cb.basis_keys, cb.noclick_keys])
    assert np.allclose(np.abs(keys), 1.0)
    gram = np.abs(keys @ keys.conj().T) / cb.dim
    off = gram[~np.eye(len(keys), dtype=bool)]
    assert off.max() < 5 / np.sqrt(cb.dim)


# ---------------------------------------------------------------------------- scaling
def test_fixed_scaling_balances_blocks():
    enc = QuantumVectorEncoder()
    eb = enc.encode_observation(synthetic_bob(250 * 200, seed=4))
    k = len(enc.layout.content_blocks)
    for name in enc.layout.content_blocks:
        mean_sq = np.mean(np.linalg.norm(eb.block(name), axis=1) ** 2) * k
        low = 0.7 if name == "stats" else 0.85  # stats: no-click fractions are 0 without losses (13/16)
        assert low < mean_sq < 1.15, (name, mean_sq)
    assert 0.9 < np.mean(np.linalg.norm(eb.vectors, axis=1) ** 2) < 1.05


def test_unit_block_norm_mode():
    enc = QuantumVectorEncoder(EncoderConfig(block_norm="unit", dtype="complex128"))
    eb = enc.encode_observation(synthetic_bob(2_500, seed=5))
    k = len(enc.layout.content_blocks)
    for name in enc.layout.content_blocks:
        assert np.allclose(np.linalg.norm(eb.block(name), axis=1), 1 / np.sqrt(k))


def test_ablation_view():
    eb = QuantumVectorEncoder(SMALL).encode_observation(synthetic_bob(320))
    only = eb.only(["stats"])
    assert np.array_equal(only.block("stats"), eb.block("stats"))
    assert np.count_nonzero(only.vectors) == np.count_nonzero(eb.block("stats"))
    with pytest.raises(KeyError):
        eb.only(["nope"])


# ---------------------------------------------------------------------------- leakage & information
def test_encoder_accepts_only_bob_observations():
    st_ = RngStreams(1)
    batch = LocalEngine().generate(build_schedule(500, pauli_measurements(), BASES, st_), st_)
    enc = QuantumVectorEncoder()
    with pytest.raises(LeakageError):
        enc.encode([batch])
    with pytest.raises(LeakageError):
        enc.encode_observation(batch.truth)


def test_vectors_identical_whatever_alice_does():
    """End-to-end structural no-signalling: same seed, different Alice behaviour, identical vectors."""
    conds = (AliceCondition("I"), AliceCondition("X", UnitarySpec("X")), pauli_measurements()[2])
    sched = build_schedule(2_500, conds, BASES, RngStreams(5), design="blocks", block_size=250)
    enc = QuantumVectorEncoder()
    ref = enc.encode_observation(LocalEngine().generate(sched, RngStreams(5)).bob)
    for cond in conds:
        other = enc.encode_observation(LocalEngine().generate(sched.with_single_condition(cond), RngStreams(5)).bob)
        assert np.array_equal(ref.vectors, other.vectors), cond.name


def _window_labels(batch, window_ids, w):
    return batch.truth.label[window_ids * w]  # analysis side: hidden labels joined AFTER encoding


def test_encoding_preserves_a_synthetic_leak():
    """Positive control: a known bias of Bob's outcomes must survive encoding."""
    conds = (AliceCondition("I"), AliceCondition("X", UnitarySpec("X")))
    st_ = RngStreams(6)
    sched = build_schedule(250 * 200, conds, BASES, st_, design="blocks", block_size=250)
    batch = SyntheticLeakSource.alternating(LocalEngine(), 0.05, 2).generate(sched, st_)
    enc = QuantumVectorEncoder()
    wa = window_arrays_from_observation(batch.bob, 250, enc.catalog)
    z_all = enc.encode_statistics(wa)[:, enc.stat_names.index("z_all")]
    labels = _window_labels(batch, wa.window_ids, 250)
    a, b = z_all[labels == 0], z_all[labels == 1]
    se = np.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size)
    assert (a.mean() - b.mean()) / se > 10  # expected shift 2 * 0.1 * sqrt(250) = 3.2 per window
    assert np.isclose(a.mean() - b.mean(), 4 * 0.05 * np.sqrt(250), atol=5 * se)


def test_no_label_dependence_of_features_under_quantum_null():
    """Quantum data: per-window features must not differ between Alice's hidden choices."""
    conds = pauli_measurements()[1:]  # Alice measures Y or Z (steering), CausalEngine: Bob's bits do change
    st_ = RngStreams(7)
    sched = build_schedule(250 * 400, conds, BASES, st_, design="blocks", block_size=250)
    batch = CausalEngine().generate(sched, st_)
    enc = QuantumVectorEncoder()
    wa = window_arrays_from_observation(batch.bob, 250, enc.catalog)
    feats = np.hstack([enc.encode_statistics(wa), enc.encode_basis_hist(wa)])
    labels = _window_labels(batch, wa.window_ids, 250)
    pvals = []
    for j in range(feats.shape[1]):
        x, y = feats[labels == 0, j], feats[labels == 1, j]
        if x.std() > 0 and y.std() > 0:
            pvals.append(st.ttest_ind(x, y, equal_var=False).pvalue)
    assert min(holm_adjust(pvals)) > 1e-3


def test_no_click_events_are_encoded():
    bob = synthetic_bob(2_500, seed=8, loss=0.2)
    enc = QuantumVectorEncoder()
    wa = window_arrays_from_observation(bob, 250, enc.catalog)
    stats = enc.encode_statistics(wa)
    frac = stats[:, [enc.stat_names.index(f"no_click_frac[{b}]") for b in "XYZ"]]
    assert abs(frac.mean() - 0.2) < 0.02
    seq = enc.encode_hrr_sequence(wa.slice(0, 1))[0]
    t = int(np.flatnonzero(wa.outcome[0] == NO_CLICK)[0])
    key = np.roll(enc.seq_codebook.noclick_keys[wa.basis[0, t]], t)
    assert abs(np.real(seq @ key.conj()) / enc.seq_codebook.dim - 1.0) < 0.5
