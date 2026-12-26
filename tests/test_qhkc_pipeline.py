"""QHKC: Bob's decoders, controls, leakage audit, statistics, the exploratory runner and the isolation
from stages 4 and 6."""
import hashlib
import subprocess
from pathlib import Path

import numpy as np
import pytest

from holo_quant.qhkc import controls, decoders
from holo_quant.qhkc.experiments import Runner, physics_family
from holo_quant.qhkc.keys import make_keys
from holo_quant.qhkc.leakage import audit_arrays, audit_builtins, audit_imports, audit_signatures, run_audit
from holo_quant.qhkc.model import PhysicsConfig, program_constant, program_idle, program_random, program_window, simulate
from holo_quant.qhkc.stats import auc_summary, rate_summary
from holo_quant.qhkc.view import BobView, LeakageError, Protocol
from holo_quant.rng import RngStreams

ROOT = Path(__file__).resolve().parents[1]
KEYS = make_keys(1, 128)
P = Protocol(KEYS, 2048)


def _record(program, cfg=PhysicsConfig(), seed=5110, path="t"):
    return simulate(P, program, cfg, RngStreams(seed).child(path))


# ------------------------------------------------------------------ decoders
def test_matched_filter_formula_on_a_hand_built_view():
    slots = np.arange(P.n_slots)
    view = BobView(slots, np.zeros(P.n_slots), np.tile(KEYS.k1, P.n_frames), ("Z",))
    f = decoders.series_features(view, P)
    assert f["S1[Z]"] == 1.0 and np.isclose(f["S0[Z]"], KEYS.cross_correlation())
    assert np.isclose(f["mf_delta"], 1 - KEYS.cross_correlation())
    ds, sym = decoders.decode_frames(view, P)
    assert (sym == 1).all() and np.allclose(ds, 1 - KEYS.cross_correlation())


def test_decoders_accept_only_bobs_view():
    rec = _record(program_constant(P, 0))
    for bad in (rec, rec.hidden, {"outcome": rec.bob.outcome}):
        with pytest.raises(LeakageError):
            decoders.series_features(bad, P)
    decoders.series_features(rec.bob, P)


def test_cusum_is_the_recursive_definition():
    z = np.random.default_rng(0).choice([-1, 1], 500)
    g, ref = decoders.cusum(z, 0.1), []
    acc = 0.0
    for x in z:
        acc = max(0.0, acc + np.log1p(0.1 * x))
        ref.append(acc)
    assert np.allclose(g, ref)


def test_strong_planted_signal_is_decoded_onset_found_and_frames_read():
    rng = np.random.default_rng(1)
    prog = program_random(P, rng)
    view = controls.plant_signal(_record(prog).bob, prog, 0.6, rng)
    _, sym = decoders.decode_frames(view, P)
    assert np.mean(sym == prog.symbols) > 0.95 and view.synthetic
    win = program_window(P, 1, 700, 1500)
    v = controls.plant_signal(_record(win).bob, win, 0.5, rng)
    r = decoders.detect_onset(v, P, 0.3, threshold=8.0)
    assert r["symbol"] == 1 and 700 <= r["alarm"] < 900 and abs(r["onset"] - 700) < 60 and abs(r["offset"] - 1500) < 60


def test_supervised_baselines_learn_a_planted_signal_and_nothing_from_physics():
    rng = np.random.default_rng(2)
    recs = {c: [_record(program_constant(P, c), seed=5111, path=f"{c}/{i}") for i in range(40)] for c in (0, 1)}
    y = np.r_[np.zeros(40), np.ones(40)]
    for eps, lo, hi in ((0.15, 0.9, 1.01), (0.0, 0.2, 0.8)):
        views = [controls.plant_signal(r.bob, r.hidden.program, eps, rng) for c in (0, 1) for r in recs[c]]
        tr, te = views[::2], views[1::2]
        ytr, yte = y[::2], y[1::2]
        lr = decoders.RidgeLogistic().fit(decoders.feature_matrix(tr, P), ytr)
        hc = decoders.HoloCubeDecoder(512).fit(np.array([decoders.chip_profile(v, P) for v in tr]), ytr)
        for s in (lr.score(decoders.feature_matrix(te, P)), hc.score(np.array([decoders.chip_profile(v, P) for v in te]))):
            assert lo <= auc_summary(s, yte)["auc"] <= hi, eps


# ------------------------------------------------------------------ controls
def test_controls_do_what_they_claim():
    prog = program_window(P, 0, 256, 768)
    rec = _record(prog)
    v = controls.plant_signal(rec.bob, prog, 0.3, np.random.default_rng(3))
    assert v.synthetic and np.array_equal(v.outcome[~prog.active], rec.bob.outcome[~prog.active])
    decoy = controls.decoy_protocol(P, 999)
    assert not np.array_equal(decoy.keys.k0, KEYS.k0) and decoy.n_slots == P.n_slots
    for d in (decoy.keys.k0, decoy.keys.k1):
        for k in (KEYS.k0, KEYS.k1):
            assert abs(np.mean(d.astype(float) * k)) <= 4 / KEYS.length
    sh = controls.shuffle_within_frames(rec.bob, P, np.random.default_rng(4))
    for f in range(P.n_frames):
        sl = slice(f * P.frame_length, (f + 1) * P.frame_length)
        assert sorted(zip(sh.basis[sl], sh.outcome[sl])) == sorted(zip(rec.bob.basis[sl], rec.bob.outcome[sl]))
    two = controls.two_party_scores(_record(program_constant(P, 1), PhysicsConfig(family="projective")), P)
    assert abs(two["T1"] - 0.5) < 0.1 and abs(two["T0"] - KEYS.cross_correlation() / 2) < 0.1


# ------------------------------------------------------------------ leakage
def test_leakage_audit_passes_and_its_detectors_work():
    for fam in ("projective", "rotation", "amplitude_damping"):
        audit = run_audit(P, PhysicsConfig(family=fam), lambda: RngStreams(5112).child("audit"))
        assert audit["passed"], audit
    assert run_audit(P, PhysicsConfig(model="register", bob_eta=0.3), lambda: RngStreams(5112).child("r"))["passed"]
    assert audit_arrays({"outcome": np.zeros(3), "alice_symbol": np.zeros(3)})
    assert audit_imports({"decoders.py": "from .model import simulate\nfrom .view import BobView\n"})
    assert audit_imports({"decoders.py": "import pickle\n"})
    assert not audit_builtins()
    assert audit_builtins({"decoders.py": "x = open('hidden.npz').read()"})
    assert audit_builtins({"decoders.py": "f = eval('1')"})
    assert not audit_signatures()


def test_bob_outcomes_are_bitwise_identical_for_c0_c1_c2_with_common_randomness():
    for fam in ("projective", "flip", "dephasing", "amplitude_damping"):
        cfg = PhysicsConfig(family=fam, order="bob_first")
        recs = [simulate(P, prog, cfg, RngStreams(5113).child("crn"))
                for prog in (program_idle(P), program_constant(P, 0), program_constant(P, 1))]
        assert all(np.array_equal(r.bob.outcome, recs[0].bob.outcome) for r in recs), fam
        assert not np.array_equal(recs[1].hidden.alice_outcome, recs[2].hidden.alice_outcome) or fam != "projective"


# ------------------------------------------------------------------ statistics and runner
def test_statistics_helpers():
    y = np.r_[np.zeros(200), np.ones(200)]
    null = auc_summary(np.random.default_rng(5).standard_normal(400), y)
    assert abs(null["auc"] - 0.5) < 0.1 and null["chance_equivalent"]
    sig = auc_summary(np.r_[np.zeros(200), np.ones(200)] + np.random.default_rng(6).standard_normal(400), y)
    assert sig["auc"] > 0.7 and sig["p_two_sided"] < 1e-6 and not sig["chance_equivalent"]
    r = rate_summary(50, 100)
    assert r["ci95"][0] < 0.5 < r["ci95"][1] and r["p_two_sided_vs"]["p"] > 0.9


def test_runner_refuses_confirmatory_and_foreign_seeds():
    for seed in (20261125, 20261130, 9107, 42):
        with pytest.raises(ValueError):
            Runner({"seed": seed}, log=lambda *a: None)


def test_quick_exploratory_run_end_to_end():
    from holo_quant.qhkc.__main__ import QUICK
    cfg = {**QUICK, "seed": 5198, "positive_eps": [0.3], "families": ["projective", "amplitude_damping"]}
    res = Runner(cfg, log=lambda *a: None).run()
    assert res["X_exact"]["max_bob_tv"] < 1e-12 and res["X_exact"]["min_joint_tv_chip"] > 0
    assert all(a["passed"] for a in res["L_audit"].values())
    assert res["P_N_controls"]["positive"]["0.3"]["mf_delta"]["auc"] > 0.95             # synthetic: pipeline has power
    neg = res["P_N_controls"]["negative"]
    assert abs(neg["decoy_keys"]["auc"] - 0.5) < 0.3 and abs(neg["within_frame_shuffle"]["auc"] - 0.5) < 0.3
    assert res["J_two_party"]["accuracy"]["rate"] > 0.9                                 # oracle with Alice's data
    assert res["S_sensitivity"]["exact"]["bob_law_max_tv"] > 0.01
    pf = physics_family(res)
    assert pf["tests"] == len(res["E1_discrimination"]) * 2 * len(next(iter(res["E1_discrimination"].values()))["C1_vs_C2"])


# ------------------------------------------------------------------ isolation from stages 4 and 6
STAGE4 = {"preregistration.yaml": "30e20845a6b5daf4c29e28e292fa57604e42f13727253515caaf39e7017b7dad",
          "preregistration.lock.json": "50e37d23cafb36314df0b7e0f366af3e22f934b8b123081d51ca5c36f67e24f4",
          "reports/E_decoding_s20261125_30e20845/decoding_report.json":
              "45dc861043fd0e20f3f008ec80cfb9c7c1ea038aab6775605641d03a73c0beff"}


def test_stage4_files_are_unchanged():
    for rel, sha in STAGE4.items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == sha, rel


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git repository not available")


def test_stage6_line_is_preserved_and_qhkc_only_adds_files():
    tag = _git("tag", "-l", "stage6-v0.3-agreed")
    if not tag:
        pytest.skip("stage-6 tag not present in this clone")
    assert _git("rev-parse", "stage6-v0.3-agreed^{commit}") == "225c122ada488495faa5a4f84c925b02f7b630c2"
    changed = _git("diff", "--name-only", "1d03a606957acdf806555f857efe4ce9efe90c7d", "--", "src", "tests", "docs",
                   "preregistration.yaml", "preregistration.lock.json", "README.md", "pyproject.toml").splitlines()
    untracked = _git("ls-files", "--others", "--exclude-standard").splitlines()
    for path in changed + untracked:
        # not QHKC work: the README rewritten at the owner's request (2026-12-25), the dream experiment, local editor settings
        if path in ("README.md", "README.ru.md", "docs/README.md") or path.startswith(("src/holo_quant/dream_link/", "docs/dream_link/", ".vscode/")) or path == "tests/test_dream_link.py":
            continue
        assert "qhkc" in path.lower() or path.startswith("reports/QHKC"), path
