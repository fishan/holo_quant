"""Stage B of the v3 validation: the independent reference engines and their comparison with qhkc_sim."""
import ast
import copy
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from holo_quant.qhkc_ref import compare as C
from holo_quant.qhkc_ref import scenarios as sc
from holo_quant.qhkc_ref import spec as S
from holo_quant.qhkc_ref.engine_dilation import DilationEngine, compress, embed, gram_reduced, purify

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "configs" / "qhkc_sim_v3_stage_b.json").read_text(encoding="utf-8"))
TOL = CFG["tolerances"]
AB = [("A", 2), ("B", 2)]


@pytest.fixture(scope="module")
def specs():
    return {s["name"]: s for s in sc.build_all(CFG["scenarios"], 5398)}


# ---------------------------------------------------------------------- independence
def test_reference_package_does_not_import_the_simulator():
    for f in (ROOT / "src/holo_quant/qhkc_ref").glob("*.py"):
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                assert node.level <= 1 and not (node.module or "").startswith("holo_quant"), f
            if isinstance(node, ast.Import):
                assert not any(a.name.startswith("holo_quant") for a in node.names), f
    code = ("import sys, holo_quant.qhkc_ref.engine_trajectories, holo_quant.qhkc_ref.scenarios, holo_quant.qhkc_ref.compare;"
            "bad=[m for m in sys.modules if m.startswith(('holo_quant.qhkc_sim','holo_quant.qhkc.','holo_quant.holographic'))];"
            "sys.exit(len(bad))")
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    assert subprocess.run([sys.executable, "-c", code], env=env).returncode == 0


def test_simulator_does_not_import_the_reference():
    for f in (ROOT / "src/holo_quant/qhkc_sim").rglob("*.py"):
        text = f.read_text(encoding="utf-8")
        assert "qhkc_ref" not in text and "qhkc_v3" not in text, f


def test_seed_guard():
    from holo_quant.qhkc_v3 import check_seed

    assert check_seed(5201) == 5201
    for bad in (5200, 5400, 20261130, 5130):
        with pytest.raises(ValueError):
            check_seed(bad)


# ---------------------------------------------------------------------- neutral format
def test_specs_cover_the_fourteen_groups_and_round_trip(specs):
    assert {s["group"] for s in specs.values()} == set(sc.GROUPS) and len(sc.GROUPS) == 14
    for s in specs.values():
        assert S.validate(json.loads(S.dumps(s))) == s
        if "ns" in s:
            ref = specs[f"{s['group']}/{s['ns']['reference']}"]
            assert ref["initial"] == s["initial"] and ref["times"] == s["times"]
            mine = [e for e in s["events"] if e["party"] != "A"]
            assert mine == [e for e in ref["events"] if e["party"] != "A"]


def test_alice_variants_differ_only_in_terms_on_alices_own_subsystems(specs):
    for s in specs.values():
        if "ns" not in s:
            continue
        ref = specs[f"{s['group']}/{s['ns']['reference']}"]
        for key in ("hamiltonian", "dissipators"):
            extra = [t for t in s[key] if t not in ref[key]]
            assert all(set(t["on"]) <= {"A", "A1", "A2", "MA"} for t in extra), s["name"]
            assert all(t in s[key] for t in ref[key]), s["name"]


def test_category_one_specs_have_no_term_joining_alice_and_bob(specs):
    for s in specs.values():
        groups = {n: {n} for n in S.names(s)}
        for t in s["hamiltonian"] + s["dissipators"] + s["events"]:
            merged = set().union(*(groups[n] for n in t["on"]))
            for n in merged:
                groups[n] = merged
        linked = any(a.startswith("A") and "B" in g for a, g in groups.items())
        assert linked == (s["category"] in (2, "preparation")), s["name"]


def test_validation_rejects_ill_formed_scenarios(specs):
    good = specs["S05_sequential/full"]
    cases = []
    for path, change in (("incomplete instrument", lambda s: s["events"][0]["branches"].pop()),
                         ("non-hermitian H", lambda s: s["hamiltonian"][0].update(op=S.enc(sc.SM))),
                         ("negative rate", lambda s: s["dissipators"].append(sc.term(sc.SM, ["B"], -0.1))),
                         ("time coincidence up to rounding", lambda s: s["events"][0].update(time=0.3 + 1e-14)),
                         ("bad initial", lambda s: s["initial"].update(data=S.enc(np.eye(4)))),
                         ("duplicate label", lambda s: s["events"][1].update(label=s["events"][0]["label"]))):
        s = copy.deepcopy(good)
        change(s)
        cases.append((path, s))
    for path, s in cases:
        with pytest.raises(S.SpecError):
            S.validate(s)
            pytest.fail(path)


# ---------------------------------------------------------------------- R2 building blocks
def test_dilation_linear_algebra():
    rng = np.random.default_rng(5397)
    a, b = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)) for n in (2, 3))
    dims = [2, 3, 2]
    assert np.allclose(embed(b, dims, [1]), np.kron(np.kron(np.eye(2), b), np.eye(2)))
    big = embed(np.kron(a, b), dims, [2, 1])                    # operator order differs from the global order
    assert np.allclose(big, np.kron(np.kron(np.eye(2), b), a))
    m = rng.normal(size=(12, 40)) + 1j * rng.normal(size=(12, 40))
    m /= np.linalg.norm(m)
    c = compress(m)
    assert c.shape == (12, 12) and np.allclose(c @ c.conj().T, m @ m.conj().T)
    rho = m @ m.conj().T
    assert np.allclose(purify(rho) @ purify(rho).conj().T, rho)
    t = rho.reshape(2, 3, 2, 2, 3, 2)
    assert np.allclose(gram_reduced(m, dims, [0, 2]), np.einsum("ajbcjd->abcd", t).reshape(4, 4))


def test_chsh_formula_equals_direct_maximisation_over_directions():
    """Horodecki's formula used by all engines, checked by brute-force optimisation of the settings."""
    from scipy.optimize import minimize

    from holo_quant.qhkc_ref.engine_dilation import chsh, corr_matrix

    rho = 0.9 * sc.dm(sc.partial(math.pi / 8)) + 0.1 * np.eye(4) / 4
    t = corr_matrix(rho)
    vec = lambda th, ph: np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])   # noqa: E731

    def neg(x):
        a0, a1, b0, b1 = (vec(*x[2 * i:2 * i + 2]) for i in range(4))
        return -(a0 @ t @ (b0 + b1) + a1 @ t @ (b0 - b1))

    rng = np.random.default_rng(5396)
    best = -min(minimize(neg, rng.uniform(0, np.pi, 8)).fun for _ in range(12))
    assert abs(best - chsh(rho)) < 1e-6


# ---------------------------------------------------------------------- engines
def _pair(name, specs):
    pytest.importorskip("qutip")
    from holo_quant.qhkc_ref.engine_qutip import QutipEngine
    from holo_quant.qhkc_v3.engine_sim import SimEngine

    s = specs[name]
    cls = S.tolerance_class(s)
    return s, cls, {"E0": SimEngine(s, CFG["max_step"][cls]).run(), "R1": QutipEngine(s).run(), "R2": DilationEngine(s).run()}


@pytest.mark.parametrize("name", ["S01_preparation/ising_fields", "S03_alice_local_ops/cosine_pulse",
                                  "S05_sequential/full_T1", "S07_lossy_measurement/alice_lossy",
                                  "S09_decoherence/thermal_B_fields_alice_monitor", "S11_phase_damping/events_noH"])
def test_three_engines_agree(name, specs):
    s, cls, res = _pair(name, specs)
    out = C.compare_runs(res, cls, TOL)
    assert out["failures"] == []
    assert all(C.branch_consistency(r) <= TOL["linear"][cls] for r in res.values())


def test_comparison_detects_small_and_large_errors(specs):
    from holo_quant.qhkc_v3.stage_b import mutations, run_mutation

    for desc, name, bad in mutations(specs):
        if name.startswith("S12"):                            # large space: covered by the registered study
            continue
        assert run_mutation((desc, name, specs[name], bad, CFG))["detected"], desc


def test_conditional_state_is_not_bobs_unconditional_state(specs):
    """Alice's X measurement steers the conditional states apart although rho_B itself stays put."""
    _, _, res = _pair("S02_alice_measurement/X", specs)
    _, _, idle = _pair("S02_alice_measurement/idle", specs)
    for k, r in res.items():
        last = r["states"][-1]
        plus, minus = (b["reduced"]["B"] for b in last["branches"].values())
        assert C.trace_distance(plus, minus) > 0.3
        assert C.trace_distance(last["reduced"]["B"], idle[k]["states"][-1]["reduced"]["B"]) < 1e-8


def test_process_tensor_tomography_matches_and_sees_a_real_link(specs):
    from holo_quant.qhkc_v3.engine_sim import SimEngine

    ups = {}
    for v in ("alice_idle", "alice_unitaries", "coupled_idle", "coupled_alice_unitaries"):
        s = specs[f"S14_multi_time/{v}"]
        ups[v] = SimEngine(s).process()["upsilon"]
        assert np.max(np.abs(DilationEngine(s).process_tomography() - ups[v])) < 1e-9
        assert abs(np.trace(ups[v]) - 1) < 1e-10 and np.linalg.eigvalsh(ups[v]).min() > -1e-10
    assert C.trace_distance(ups["alice_idle"], ups["alice_unitaries"]) < 1e-10
    assert C.trace_distance(ups["coupled_idle"], ups["coupled_alice_unitaries"]) > 0.1


def test_trajectories_reproduce_exponential_decay():
    from holo_quant.qhkc_ref.engine_trajectories import TrajectoryEngine

    s = sc.make("dev", "decay", [("B", 2)], sc.basis(2, 1), [0.0, 0.5, 1.5], dissipators=[sc.term(sc.SM, ["B"], 1.0)],
                observe={"reduced": [["B"]]})
    est = TrajectoryEngine(s, 20000, 5395).estimate([["B"]])
    for t, st in zip(est["times"], est["states"]):
        x = st["B"]
        assert abs(x["mean"][1, 1].real - math.exp(-t)) <= 5 * x["sem_re"][1, 1] + 1e-12


def test_runner_never_overwrites(tmp_path):
    from holo_quant.qhkc_v3 import stage_b

    with pytest.raises(SystemExit):
        stage_b.main(["--config", str(ROOT / "configs/qhkc_sim_v3_stage_b.json"), "--out", str(tmp_path)])
