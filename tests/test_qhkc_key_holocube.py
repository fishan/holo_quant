"""QHKC KH-v1: the key-driven HoloCube decoder (key_holocube.py), its integrity / leakage audit, its
exact equivalences with the key matched filter, the positive / negative controls it is evaluated on,
the paired-comparison statistics and the KH-v1 runner (key_holocube_experiment.py)."""
import copy
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from holo_quant.qhkc import controls, decoders, key_holocube
from holo_quant.qhkc.exact import marginal, sequence_law, total_variation
from holo_quant.qhkc.experiments import EXPLORATORY_SEEDS, RESERVED_SEEDS
from holo_quant.qhkc.key_holocube import (HolographicCodebook, KeyHoloCubeConfig, KeyHoloCubeDecoder, cell_counts)
from holo_quant.qhkc.key_holocube_experiment import DEFAULT_CONFIG, KHExperiment, load_config, save
from holo_quant.qhkc.keys import BinaryKeys, make_keys
from holo_quant.qhkc.leakage import audit_builtins, audit_imports, audit_key_decoder, audit_signatures
from holo_quant.qhkc.model import PhysicsConfig, make_program, program_constant, program_idle, simulate
from holo_quant.qhkc.operations import bob_measurements, chip_instruments, source_state
from holo_quant.qhkc.stats import (auc_summary, decision_summary, delong, paired_comparison, roc_points, separation)
from holo_quant.qhkc.view import BobView, LeakageError, Protocol
from holo_quant.rng import RngStreams

ROOT = Path(__file__).resolve().parents[1]
KEYS = make_keys(1, 64)
P = Protocol(KEYS, 1024)                     # 16 frames of L = 64; 3 bases -> 192 cells
SMALL = KeyHoloCubeConfig(dimension=2048)


def _record(program, seed=5199, path="kh", cfg=PhysicsConfig(), protocol=P):
    return simulate(protocol, program, cfg, RngStreams(seed).child(path))


def _views(n, symbol, eps, seed=5199, tag="v"):
    out = []
    for i in range(n):
        rec = _record(program_constant(P, symbol), seed, f"{tag}{symbol}-{i}")
        v = controls.plant_signal(rec.bob, rec.hidden.program, eps, RngStreams(seed).child(f"{tag}{symbol}-{i}").get("synthetic_leak"))
        out.append(BobView(v.slot, v.basis, v.outcome, v.basis_catalog))          # blinded
    return out


def _atoms(cb):
    return np.stack([cb.atom(b, p) for b in range(cb.n_bases) for p in range(cb.frame_length)])    # (nb L, D)


def _kappa(keys, nb, symbol):
    return np.tile(keys.chips(symbol).astype(float), nb)                                         # cell order (beta, p)


# ------------------------------------------------------------------ keys and codebook
def test_keys_are_reproducible_and_untouched_by_decoders():
    fp = KEYS.fingerprint()
    assert make_keys(1, 64).fingerprint() == fp and make_keys(2, 64).fingerprint() != fp
    for cfg in (SMALL, KeyHoloCubeConfig(dimension=512, codebook_seed=9), KeyHoloCubeConfig(dimension=256, codebook_kind="orthogonal")):
        dec = KeyHoloCubeDecoder(P, cfg)
        dec.decode_many(_views(2, 1, 0.1))
    assert KEYS.fingerprint() == fp and not KEYS.k0.flags.writeable and not KEYS.k1.flags.writeable


def test_codebook_is_deterministic_data_and_key_independent():
    a, b = HolographicCodebook(SMALL, 3, 64), HolographicCodebook(SMALL, 3, 64)
    assert np.array_equal(a.basis_atoms, b.basis_atoms) and np.array_equal(a.position_atoms, b.position_atoms)
    c = HolographicCodebook(KeyHoloCubeConfig(dimension=2048, codebook_seed=2), 3, 64)
    assert not np.allclose(a.position_atoms, c.position_atoms)
    assert np.allclose(np.abs(a.position_atoms), 1) and not a.position_atoms.flags.writeable
    # the codebook of a decoder does not depend on the keys
    other = Protocol(make_keys(77, 64), 1024)
    assert np.array_equal(KeyHoloCubeDecoder(P, SMALL).codebook.position_atoms,
                          KeyHoloCubeDecoder(other, SMALL).codebook.position_atoms)
    g = _atoms(a) @ np.conj(_atoms(a)).T
    off = np.abs(g - np.diag(np.diag(g)))
    assert np.allclose(np.diag(g), 2048) and off.max() / 2048 < 6 / np.sqrt(2048)       # quasi-orthogonal
    o = HolographicCodebook(KeyHoloCubeConfig(dimension=256, codebook_kind="orthogonal"), 3, 64)
    assert np.allclose(_atoms(o) @ np.conj(_atoms(o)).T, 256 * np.eye(192), atol=1e-9)  # exactly orthogonal
    with pytest.raises(ValueError):
        HolographicCodebook(KeyHoloCubeConfig(dimension=128, codebook_kind="orthogonal"), 3, 64)


def test_configuration_is_validated_and_immutable():
    for kw in ({"dimension": 0}, {"response": "energy"}, {"codebook_kind": "hrr"}, {"tie_tolerance": -1}):
        with pytest.raises(ValueError):
            KeyHoloCubeConfig(**kw)
    with pytest.raises(AttributeError):
        SMALL.dimension = 4
    dec = KeyHoloCubeDecoder(P, SMALL)
    with pytest.raises(ValueError):                     # a shared codebook must match the configuration
        KeyHoloCubeDecoder(P, KeyHoloCubeConfig(dimension=512), codebook=dec.codebook)


# ------------------------------------------------------------------ the decoder's memory: two key holograms
def test_memory_is_exactly_the_two_key_holograms_and_never_changes():
    dec = KeyHoloCubeDecoder(P, KeyHoloCubeConfig(dimension=512))
    A = _atoms(dec.codebook)
    for k in (0, 1):
        explicit = sum(KEYS.chips(k)[p] * dec.codebook.atom(b, p) for b in range(3) for p in range(64))
        assert np.allclose(dec.key_holograms[k], explicit, atol=1e-9)
        assert np.allclose(dec.key_holograms[k], _kappa(KEYS, 3, k) @ A, atol=1e-9)
        assert np.allclose(dec.prototypes[k], dec.key_holograms[k] / dec.key_norms[k], atol=1e-12)
    assert dec.pair.cube_0.n_items == dec.pair.cube_1.n_items == 1
    assert not hasattr(dec, "fit") and not hasattr(dec, "train")
    assert not dec.key_holograms.flags.writeable and not dec.prototypes.flags.writeable
    fp = dec.fingerprint()
    dec.decode_many(_views(3, 0, 0.2) + _views(3, 1, 0.2))
    dec.frames(_views(1, 1, 0.2)[0])
    assert dec.fingerprint() == fp and KeyHoloCubeDecoder(P, KeyHoloCubeConfig(dimension=512)).fingerprint() == fp


def test_record_hologram_is_the_explicit_superposition_of_bobs_events():
    dec = KeyHoloCubeDecoder(P, KeyHoloCubeConfig(dimension=512))
    v = _views(1, 1, 0.1)[0]
    sub = BobView(v.slot[:300], v.basis[:300], v.outcome[:300], v.basis_catalog)
    explicit = sum(int(b) * dec.codebook.atom(int(be), int(s) % 64) for s, be, b in zip(sub.slot, sub.basis, sub.outcome))
    dec.reset()
    dec.observe(sub)
    assert np.allclose(dec.hologram(), explicit, atol=1e-9)
    c = cell_counts(sub, P)
    assert c.shape == (3, 64) and c.sum() == sub.outcome.sum() and np.abs(c).sum() <= 300


def test_similarity_formulas_decision_and_margin():
    v = _views(1, 0, 0.1)[0]
    for response in ("correlation", "inner"):
        dec = KeyHoloCubeDecoder(P, KeyHoloCubeConfig(dimension=1024, response=response))
        out = dec.decode(v)
        dec.observe(v)
        r = dec.hologram()
        dec.reset()
        inner = [np.real(np.vdot(dec.key_holograms[k], r)) for k in (0, 1)]             # Re <R, H_k>
        if response == "correlation":
            s = [inner[k] / (np.linalg.norm(r) * dec.key_norms[k]) for k in (0, 1)]
        else:
            s = [inner[k] / (1024 * len(v)) for k in (0, 1)]
        assert np.allclose([out["s0"], out["s1"]], s, rtol=0, atol=1e-12)
        assert out["delta"] == out["s1"] - out["s0"] and out["margin"] == abs(out["delta"])
        assert out["symbol"] == int(out["delta"] > 0) and out["n"] == len(v) and out["valid"]


# ------------------------------------------------------------------ equivalence with the matched filter
def test_orthogonal_codebook_inner_read_out_is_the_matched_filter_exactly():
    views = _views(4, 0, 0.05) + _views(4, 1, 0.05)
    dec = KeyHoloCubeDecoder(P, KeyHoloCubeConfig(dimension=256, codebook_kind="orthogonal", response="inner"))
    out = dec.decode_many(views)
    for k, name in ((0, "s0"), (1, "s1")):
        mf = np.array([decoders.chip_products(v, P, k).mean() for v in views])
        assert np.allclose(out[name], mf, rtol=0, atol=1e-12)
    assert np.allclose(out["delta"], decoders.score_series(views, P)["mf_delta"], rtol=0, atol=1e-12)


def test_orthogonal_codebook_correlation_read_out_is_a_positive_rescaling_of_the_matched_filter():
    views = _views(4, 0, 0.05) + _views(4, 1, 0.05)
    dec = KeyHoloCubeDecoder(P, KeyHoloCubeConfig(dimension=256, codebook_kind="orthogonal"))
    out = dec.decode_many(views)
    mf = decoders.score_series(views, P)["mf_delta"]
    norms = np.array([np.linalg.norm(cell_counts(v, P)) for v in views])
    n = np.array([len(v) for v in views])
    assert np.allclose(out["delta"], n * mf / (norms * np.sqrt(3 * 64)), rtol=0, atol=1e-12)
    nz = mf != 0
    assert np.array_equal(out["symbol"][nz], (mf[nz] > 0).astype(np.int8))           # identical decisions


def test_random_codebook_inner_read_out_is_matched_filter_plus_codebook_crosstalk():
    views = _views(3, 1, 0.05)
    dec = KeyHoloCubeDecoder(P, KeyHoloCubeConfig(dimension=512, response="inner"))
    A = _atoms(dec.codebook)
    E = A @ np.conj(A).T - 512 * np.eye(192)                                          # Gram - D I
    out = dec.decode_many(views)
    for i, v in enumerate(views):
        c = cell_counts(v, P).ravel()
        for k, name in ((0, "s0"), (1, "s1")):
            mf = decoders.chip_products(v, P, k).mean()
            crosstalk = np.real(c @ E @ _kappa(KEYS, 3, k)) / (512 * len(v))
            assert np.isclose(out[name][i], mf + crosstalk, rtol=0, atol=1e-10)
            assert crosstalk != 0                                                     # it is not the MF exactly


def test_the_keys_are_what_the_decoder_uses():
    views = _views(3, 0, 0.1) + _views(3, 1, 0.1)
    ref = KeyHoloCubeDecoder(P, SMALL).decode_many(views)
    swapped = Protocol(BinaryKeys(KEYS.k1, KEYS.k0, KEYS.key_seed, ("K1", "K0")), P.n_slots)
    sw = KeyHoloCubeDecoder(swapped, SMALL).decode_many(views)
    assert np.allclose(sw["delta"], -ref["delta"], rtol=0, atol=1e-14)
    decoy = KeyHoloCubeDecoder(controls.decoy_protocol(P, 1001), SMALL).decode_many(views)
    assert not np.allclose(decoy["delta"], ref["delta"])
    assert (ref["delta"][3:] > 0).all() and (ref["delta"][:3] < 0).all()               # eps 0.1 -> clear signal


# ------------------------------------------------------------------ accepted inputs, ties, empty and invalid records
def test_decoder_accepts_only_bobs_view_and_the_agreed_catalog():
    dec = KeyHoloCubeDecoder(P, SMALL)
    rec = _record(program_constant(P, 1))
    for bad in (rec, rec.hidden, rec.bob.to_arrays(), rec.bob.outcome):
        with pytest.raises(LeakageError):
            dec.decode(bad)
        with pytest.raises(LeakageError):
            dec.decode_many([bad])
    with pytest.raises(TypeError):
        KeyHoloCubeDecoder(KEYS, SMALL)
    wrong = BobView(rec.bob.slot, rec.bob.basis, rec.bob.outcome, ("Z", "Y", "X"))
    with pytest.raises(ValueError):
        dec.decode(wrong)
    with pytest.raises(ValueError):
        dec.frames(wrong)
    with pytest.raises(ValueError):                       # invalid outcomes never reach a decoder
        BobView(rec.bob.slot, rec.bob.basis, np.zeros(len(rec.bob)), rec.bob.basis_catalog)


def test_empty_record_and_ties():
    dec = KeyHoloCubeDecoder(P, SMALL)
    empty = BobView(np.zeros(0), np.zeros(0), np.zeros(0), P.bob_bases)
    out = dec.decode(empty)
    assert out == {"s0": 0.0, "s1": 0.0, "delta": 0.0, "symbol": 0, "margin": 0.0, "tie": True, "valid": False, "n": 0}
    # a record on cells where K0 = K1 carries no key information: MF Delta S = 0 exactly (tie -> 0)
    same = np.nonzero(KEYS.k0 == KEYS.k1)[0]
    slots = np.concatenate([same + 64 * f for f in range(16)])
    rng = np.random.default_rng(0)
    v = BobView(slots, rng.integers(0, 3, slots.size), rng.choice([-1, 1], slots.size), P.bob_bases)
    ds, sym = decoders.decode_frames(v, P)
    assert np.all(ds[np.bincount(slots // 64, minlength=16) > 0] == 0) and np.all(sym == 0)
    tol = KeyHoloCubeDecoder(P, KeyHoloCubeConfig(dimension=256, codebook_kind="orthogonal", response="inner",
                                                 tie_tolerance=1e-12)).decode(v)
    assert tol["tie"] and tol["symbol"] == 0 and abs(tol["delta"]) <= 1e-12
    always = KeyHoloCubeDecoder(P, KeyHoloCubeConfig(dimension=2048, tie_tolerance=10.0)).decode_many(_views(2, 1, 0.3))
    assert always["tie"].all() and (always["symbol"] == 0).all()


# ------------------------------------------------------------------ sequential use: accumulation, reset, checkpoints
def test_partial_accumulation_reset_checkpoints_and_frames():
    dec = KeyHoloCubeDecoder(P, SMALL)
    v = _views(1, 1, 0.05)[0]
    whole = dec.decode(v)
    rng = np.random.default_rng(1)
    cuts = np.r_[0, np.sort(rng.choice(np.arange(1, len(v)), 7, replace=False)), len(v)]
    dec.reset()
    for a, b in zip(cuts[:-1], cuts[1:]):
        dec.observe(BobView(v.slot[a:b], v.basis[a:b], v.outcome[a:b], v.basis_catalog))
    acc = dec.result()
    assert np.isclose(acc["delta"], whole["delta"], rtol=0, atol=1e-12) and acc["n"] == len(v)
    dec.reset()
    assert dec.result()["n"] == 0 and not dec.result()["valid"]
    for k in (1, 2, 4, 8, 16):                                                       # checkpoints = prefixes
        dec.reset()
        for f in range(k):
            s = slice(64 * f, 64 * (f + 1))
            dec.observe(BobView(v.slot[s], v.basis[s], v.outcome[s], v.basis_catalog))
        pre = BobView(v.slot[:64 * k], v.basis[:64 * k], v.outcome[:64 * k], v.basis_catalog)
        assert np.isclose(dec.result()["delta"], dec.decode(pre)["delta"], rtol=0, atol=1e-12)
    fr = dec.frames(v)
    single = [dec.decode(BobView(v.slot[64 * f:64 * (f + 1)], v.basis[64 * f:64 * (f + 1)], v.outcome[64 * f:64 * (f + 1)],
                                 v.basis_catalog))["delta"] for f in range(16)]
    assert len(fr["delta"]) == 16 and np.allclose(fr["delta"], single, rtol=0, atol=1e-12)


def test_batches_order_chunks_and_reproducibility():
    views = _views(5, 0, 0.02) + _views(5, 1, 0.02)
    a, b = KeyHoloCubeDecoder(P, SMALL), KeyHoloCubeDecoder(P, SMALL)
    fwd = a.decode_many(views)["delta"]
    assert np.array_equal(fwd, b.decode_many(views)["delta"])                         # bitwise reproducible
    assert np.allclose(a.decode_many(views[::-1])["delta"][::-1], fwd, rtol=0, atol=1e-13)
    assert np.allclose([a.decode(v)["delta"] for v in views], fwd, rtol=0, atol=1e-13)
    many = views * 30                                                                 # 300 views: crosses a chunk
    assert np.allclose(a.decode_many(many)["delta"], np.tile(fwd, 30), rtol=0, atol=1e-13)


# ------------------------------------------------------------------ leakage audit of the key decoder
def test_key_decoder_passes_the_leakage_audit():
    assert audit_imports() == [] and audit_builtins() == [] and audit_signatures() == []
    rec = _record(program_constant(P, 1))
    others = [_record(program_idle(P), path="o1").bob, _record(program_constant(P, 0), path="o2").bob]
    assert audit_key_decoder(KeyHoloCubeDecoder(P, SMALL), rec, others) == []


def test_leakage_detectors_catch_cheating_key_decoders(monkeypatch):
    text = (ROOT / "src/holo_quant/qhkc/key_holocube.py").read_text(encoding="utf-8")
    assert audit_imports({"key_holocube.py": text + "\nfrom .model import simulate\n"})
    assert audit_imports({"key_holocube.py": text + "\nfrom . import controls\n"})
    assert audit_builtins({"key_holocube.py": text + "\nx = open('labels.json')\n"})

    def peek(view, labels):
        return labels
    peek.__module__ = key_holocube.__name__
    monkeypatch.setattr(key_holocube, "peek", peek, raising=False)
    assert any("peek" in p for p in audit_signatures())

    rec = _record(program_constant(P, 1))
    others = [_record(program_idle(P), path="o1").bob]

    class Trainable(KeyHoloCubeDecoder):
        def fit(self, views, labels):
            return self

    class FlagReader(KeyHoloCubeDecoder):
        def decode(self, view):
            out = super().decode(view)
            out["delta"] += 1.0 if view.synthetic else 0.0
            return out

    class Learner(KeyHoloCubeDecoder):
        def decode(self, view):
            self.pair.cube_1.train(self.codebook.superpose(cell_counts(view, self._protocol))[None, :])
            return super().decode(view)

    assert any("training method" in p for p in audit_key_decoder(Trainable(P, SMALL), rec, others))
    assert any("synthetic flag" in p for p in audit_key_decoder(FlagReader(P, SMALL), rec, others))
    assert any("memory changed" in p for p in audit_key_decoder(Learner(P, SMALL), rec, others))


# ------------------------------------------------------------------ standard model: exact invariance of decoder outputs
@pytest.mark.parametrize("family,model", [("projective", "pair_stream"), ("rotation", "register"), ("amplitude_damping", "pair_stream")])
def test_exact_law_of_the_key_decoder_output_does_not_depend_on_alice(family, model):
    n_steps = 4
    cfg = PhysicsConfig(family=family, model=model, bob_eta=1.0 if model == "pair_stream" else 0.3)
    protocol = Protocol(KEYS, 64)
    rho0 = source_state(cfg.source, cfg.alpha, cfg.werner_p)
    inst = chip_instruments(cfg.family)
    bob = bob_measurements(protocol.bob_bases, cfg.bob_eta)
    bases = np.arange(n_steps) % 3
    progs = {name: make_program(protocol, name, s).instrument_index()[:n_steps]
             for name, s in (("C0", [-1]), ("C1", [0]), ("C2", [1]))}
    progs["chip+"], progs["chip-"] = np.ones(n_steps, int), np.full(n_steps, 2)
    laws = {}
    for name, idx in progs.items():
        probs, _, b_lab = sequence_law(rho0, [inst[i] for i in idx], [bob[b] for b in bases],
                                       refresh=1 if model == "pair_stream" else 0)
        laws[name] = marginal(probs, b_lab)
    hist = sorted(set().union(*laws.values()))
    views = [BobView(np.arange(n_steps), bases, np.where(np.array(h) == 0, 1, -1), protocol.bob_bases) for h in hist]
    delta = KeyHoloCubeDecoder(protocol, KeyHoloCubeConfig(dimension=1024)).decode_many(views)["delta"]
    out_law = {}
    for name, law in laws.items():
        m = {}
        for h, d in zip(hist, np.round(delta, 12)):
            m[d] = m.get(d, 0.0) + law.get(h, 0.0)
        out_law[name] = m
    assert max(total_variation(out_law[a], out_law[b]) for a in out_law for b in out_law) < 1e-12
    assert len(set(np.round(delta, 12))) > 1                                          # the output is not constant


# ------------------------------------------------------------------ positive control and detection
def test_planted_signal_has_the_declared_magnitude_and_eps_zero_changes_nothing():
    rec = _record(program_constant(P, 1), path="mag")
    same = controls.plant_signal(rec.bob, rec.hidden.program, 0.0, np.random.default_rng(3))
    assert np.array_equal(same.outcome, rec.bob.outcome) and same.synthetic
    idle = _record(program_idle(P), path="idle")
    untouched = controls.plant_signal(idle.bob, idle.hidden.program, 0.5, np.random.default_rng(3))
    assert np.array_equal(untouched.outcome, idle.bob.outcome)                        # only active slots
    z = []
    for i in range(20):
        r = _record(program_constant(P, 1), path=f"mag{i}")
        v = controls.plant_signal(r.bob, r.hidden.program, 0.3, np.random.default_rng(i))
        z.append(decoders.chip_products(v, P, 1))
    assert abs(np.mean(z) - 0.3) < 0.03                                               # E[b' K] = eps (+ 0 physics)


def test_strong_planted_signal_is_detected_by_both_decoders():
    views = _views(8, 0, 0.3, tag="s") + _views(8, 1, 0.3, tag="s")
    y = np.r_[np.zeros(8), np.ones(8)].astype(int)
    mf = decoders.score_series(views, P)["mf_delta"]
    kh = KeyHoloCubeDecoder(P, SMALL).decode_many(views)
    assert auc_summary(mf, y)["auc"] == 1.0 and auc_summary(kh["delta"], y)["auc"] == 1.0
    assert np.array_equal(kh["symbol"], y) and np.array_equal((mf > 0).astype(int), y)


# ------------------------------------------------------------------ statistics of the paired comparison
def test_paired_comparison_statistics():
    rng = np.random.default_rng(5)
    y = np.r_[np.zeros(300), np.ones(300)].astype(int)
    a = 0.6 * y + rng.normal(size=600)
    b = a + rng.normal(scale=0.7, size=600)
    aucs, cov = delong([a, b], y)
    assert np.isclose(aucs[0], auc_summary(a, y)["auc"]) and np.isclose(aucs[1], auc_summary(b, y)["auc"])
    c = paired_comparison(a, b, (a > 0.3).astype(int), (b > 0.3).astype(int), y, np.random.default_rng(6), 2000)
    boot_sd = (c["bootstrap_ci95"][1] - c["bootstrap_ci95"][0]) / 3.92
    assert 0.7 < boot_sd / c["delta_auc_sd"] < 1.4 and c["delta_auc"] > 0
    same = paired_comparison(a, a, (a > 0).astype(int), (a > 0).astype(int), y, rng, 0)
    assert same["delta_auc"] == 0 and same["equivalent"] and same["mcnemar"]["p"] == 1.0 and same["agreement"] == 1.0
    assert same["bootstrap_ci95"] is None
    yy = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    m = paired_comparison(yy.astype(float), yy.astype(float), yy, np.array([0, 0, 1, 1, 1, 0, 0, 0]), yy, rng, 0)
    assert m["mcnemar"] == {"only_a_correct": 3, "only_b_correct": 0, "p": 0.25}
    with pytest.raises(ValueError):
        paired_comparison(a, b[:-1], a > 0, b[:-1] > 0, y, rng, 0)
    d = decision_summary([1, 1, 0, 0, 1], [1, 0, 0, 1, 1])
    assert d["confusion"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 2} and np.isclose(d["bit_error_rate"], 0.4)
    roc = roc_points([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])
    assert roc["tpr"][0] == 1.0 and roc["tpr"][-1] == 1.0
    assert separation(a, y)["d_prime"] > 0.4


# ------------------------------------------------------------------ the KH-v1 runner
def _tiny_config():
    cfg = load_config(DEFAULT_CONFIG)
    cfg = copy.deepcopy(cfg)
    cfg.update({"seeds": [5199], "decoder": {"dimension": 1024, "codebook_seed": 1, "response": "correlation",
                                             "codebook_kind": "random", "tie_tolerance": 0.0},
                "sweep": {"dimensions": [512], "codebook_seeds": [1], "response": "correlation", "codebook_kind": "random"},
                "diagnostics": [{"name": "KH_inner_orthogonal", "dimension": 1024, "codebook_seed": 1, "response": "inner",
                                 "codebook_kind": "orthogonal"}]})
    cfg["physics"] = {"n_slots": 1024, "n_per_class": 6, "c0_series": 6,
                      "configs": [{"family": "projective"}, {"family": "projective", "model": "register", "bob_eta": 0.3,
                                                             "refresh": 0, "n_slots": 512, "n_per_class": 4}]}
    cfg["positive"]["eps"] = [0.0, 0.2]
    cfg["sequential"] = {"checkpoint_frames": [1, 2, 4], "eps": [0.0, 0.2], "frame_scenarios": ["C3", "C5"],
                         "frame_series": 3, "frame_eps": [0.0, 0.2]}
    cfg["key_controls"] = {"eps": 0.2, "decoy_key_seed": 1001, "random_key_seeds": [3001, 3002, 3003]}
    cfg["exact"] = {"n_steps": 3, "families": ["projective", "amplitude_damping"], "models": [{"model": "pair_stream"}],
                    "orders": ["alice_first", "bob_first"], "extra": []}
    cfg["statistics"]["n_boot"] = 50
    return cfg


def test_kh_runner_end_to_end_and_refuses_to_overwrite(tmp_path):
    res = KHExperiment(_tiny_config(), log=lambda *a: None).run()
    integ = res["integrity"]
    assert integ["keys_unchanged"] and integ["keys_rederived_equal"] and integ["decoder_memories_unchanged"]
    a = res["A_audit"]
    assert a["pair_stream/projective"]["passed"] and a["register/projective"]["passed"]
    assert a["primary_key_decoder"]["problems"] == [] and a["accumulation"]["passed"]
    assert all(v < 1e-12 for v in res["X_exact"]["max"].values())
    assert abs(res["a_priori"]["KH_inner_orthogonal"]["efficiency"] - 1) < 1e-12
    po = res["pooled"]
    assert po["positive"]["0.2"]["MF"]["auc"]["auc"] > 0.95 and po["positive"]["0.2"]["KH"]["auc"]["auc"] > 0.95
    assert po["sweep"]["0.2"]["KH_inner_orthogonal"]["max_abs_delta_s_diff_vs_MF"] < 1e-12
    assert po["keys"]["0.2"]["swapped_exact"] == {"MF": True, "KH": True}
    assert po["keys"]["0.2"]["controls"]["KH:swapped"]["auc"]["auc"] < 0.05
    assert len(po["keys"]["0.2"]["random_ensemble"]["MF"]["auc"]) == 3
    assert set(po["holm"]) == {"F1_physics_auc", "F1_physics_decisions", "F1_physics_marginals", "F2_comparison"}
    assert res["provenance"]["experiment_id"] == "QHKC-KH-v1" and res["provenance"]["config"]["sha256"]
    paths = save(res, tmp_path / "kh")
    assert json.loads(paths["results"].read_text(encoding="utf-8"))["status"].startswith("exploratory")
    assert "NOT confirmatory" in paths["report"].read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        save(res, tmp_path / "kh")


def test_kh_runner_refuses_reserved_and_foreign_seeds():
    for seed in (20261125, 20261130, 5100, 5200, 42):
        cfg = _tiny_config()
        cfg["seeds"] = [seed]
        with pytest.raises(ValueError):
            KHExperiment(cfg, log=lambda *a: None)


def test_kh_configuration_is_exploratory_and_writes_to_its_own_directory():
    cfg = load_config()
    assert cfg["status"].startswith("exploratory") and cfg["experiment_id"] == "QHKC-KH-v1"
    assert all(s in EXPLORATORY_SEEDS and s not in RESERVED_SEEDS for s in cfg["seeds"])
    assert cfg["output_dir_name"] != "QHKC_exploratory_s5101" and "predictions_written_before_data" in cfg
    assert cfg["decoder"]["response"] == "correlation" and cfg["positive"]["eps"] == [0.0, 0.01, 0.02, 0.05]
    assert len(cfg["key_controls"]["random_key_seeds"]) >= 10


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git repository not available")


def test_previous_qhkc_artifacts_are_not_modified():
    if not _git("rev-parse", "--verify", "--quiet", "c864690^{commit}"):
        pytest.skip("QHKC base commit not present in this clone")
    old = "reports/QHKC_exploratory_s5101"
    assert _git("diff", "--name-only", "c864690", "--", old) == ""
    assert _git("status", "--porcelain", "--", old) == ""
    for name in ("qhkc_results.json", "qhkc_report.md", "README.md"):
        blob = subprocess.run(["git", "show", f"c864690:{old}/{name}"], cwd=ROOT, capture_output=True, check=True).stdout
        assert hashlib.sha256(blob).digest() == hashlib.sha256((ROOT / old / name).read_bytes()).digest(), name
