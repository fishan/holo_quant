"""QHKC-sim v2, stage S4: alternative models (GPT boxes, collapse, Weinberg-type nonlinear QM,
Toner–Bacon hidden variables) and the model comparator. Parameters here differ from the S4 config."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from holo_quant.qhkc_sim.analysis import AliceBobStudy
from holo_quant.qhkc_sim.comparator import compare_boxes, compare_states, scenario_box
from holo_quant.qhkc_sim.correlations import trace_distance
from holo_quant.qhkc_sim.evolution import Scenario, average, run
from holo_quant.qhkc_sim.interaction import Protocol
from holo_quant.qhkc_sim.measurement import pauli_measurement
from holo_quant.qhkc_sim.models import StandardQM
from holo_quant.qhkc_sim.models.collapse import CollapseModel, grw_rate, unravel
from holo_quant.qhkc_sim.models.gpt import (Box, deterministic_boxes, local_decomposition, mixture, pr_box,
                                            quantum_box, signalling_box, tsirelson_settings, white_noise)
from holo_quant.qhkc_sim.models.hidden_variable import TonerBacon, sphere
from holo_quant.qhkc_sim.models.nonlinear import NonlinearQM
from holo_quant.qhkc_sim.operators import Y
from holo_quant.qhkc_sim.sampling import stream
from holo_quant.qhkc_sim.states import bell, bloch
from holo_quant.qhkc_sim.studies import s4_models as s4


def _pair(**kw):
    return Scenario(bell(), protocols=[Protocol("A", ("A",)), Protocol("B", ("B",))], **kw)


def _alice_measures(axis, t=0.0):
    return _pair().with_protocol(Protocol("A", ("A",), operations=[(t, pauli_measurement(axis), "A", "m")]))


# --------------------------------------------------------------------------- GPT
def test_gpt_boxes_chsh_signalling_and_local_polytope():
    pr = pr_box()
    assert abs(pr.chsh() - 4) < 1e-12 and pr.is_no_signalling() and not pr.is_local()
    assert white_noise().is_local() and all(Box(d).is_local() for d in deterministic_boxes())
    assert all(abs(Box(d).chsh()) <= 2 + 1e-12 for d in deterministic_boxes())
    a, b = tsirelson_settings()
    q = quantum_box(bell().matrix, a, b)
    assert abs(q.chsh() - 2 * math.sqrt(2)) < 1e-12 and q.is_no_signalling() and not q.is_local()
    for v in (0.3, 0.5, 0.7):
        m = mixture([pr, white_noise()], [v, 1 - v])
        assert abs(m.chsh() - 4 * v) < 1e-12 and m.is_local() == (v <= 0.5)
    w = local_decomposition(mixture([pr, white_noise()], [0.4, 0.6]))
    assert w is not None and abs(w.sum() - 1) < 1e-9 and w.min() >= -1e-12
    s = signalling_box(0.3)
    assert abs(s.signalling_a_to_b() - 0.3) < 1e-12 and s.signalling_b_to_a() < 1e-12
    with pytest.raises(ValueError):
        Box(np.zeros((2, 2, 2, 2)))


# --------------------------------------------------------------------------- nonlinear
@pytest.mark.parametrize("eps,deg", [(0.2, 30), (0.7, 45), (0.4, 70)])
def test_nonlinear_branchwise_reproduces_the_gisin_signal(eps, deg):
    th = math.radians(deg)
    times = [0.0, 0.7, 1.9]
    trees = NonlinearQM(eps).branches(_alice_measures((math.sin(th), 0, math.cos(th))), times, max_step=0.05)
    for t, tree in zip(times, trees):
        y = average(tree).ptrace("B").expectation(Y)
        assert abs(y - math.sin(th) * math.sin(2 * eps * math.cos(th) * t)) < 1e-12
        assert abs(sum(b.probability for b in tree) - 1) < 1e-12


def test_nonlinear_rules_differ_only_where_the_premise_differs():
    sc = _alice_measures((1, 0, 1))
    t = [0.0, 1.5]
    red = average(NonlinearQM(0.5, rule="reduced").branches(sc, t)[-1])
    std = average(StandardQM().branches(sc, t)[-1])
    assert trace_distance(red, std) < 1e-12                          # reduced rule: rho_B = I/2 -> no rotation
    for axis in ("z", "x"):                                          # branchwise: no signal at 0 / 90 degrees
        br = average(NonlinearQM(0.5).branches(_alice_measures(axis), t)[-1])
        assert trace_distance(br.ptrace("B"), std.ptrace("B")) < 1e-12
    assert NonlinearQM(0.1).linear is False and "Gisin" in NonlinearQM(0.1).premises[1]
    with pytest.raises(ValueError):
        NonlinearQM(0.1, rule="other")


def test_nonlinear_branchwise_signal_is_attributed_to_the_model_channel():
    # audit 2026-12: the branchwise rule postulates remote state reduction (category 3); it used to be
    # classified as "observer_changed_WITHOUT_flagged_channel", which hid where the signal comes from
    acts = {"idle": Protocol("A", ("A",)),
            "m45": Protocol("A", ("A",), operations=[(0.2, pauli_measurement((1, 0, 1)), "A", "m")]),
            "mz": Protocol("A", ("A",), operations=[(0.2, pauli_measurement("z"), "A", "m")])}
    res = AliceBobStudy(_pair(), acts, reference="idle", times=[0.0, 1.0, 2.0], model=NonlinearQM(0.4)).analyze()
    c = res["actions"]["m45"]["classification"]
    assert c["category"] == "observer_changed_via_model_channel" and c["experiment_category"] == 3
    assert c["model_channels"][0]["kind"] == "remote_state_reduction"
    assert res["actions"]["mz"]["classification"]["category"] == "joint_only"
    assert max(res["holevo_over_actions"]) > 1e-3


# --------------------------------------------------------------------------- collapse
def test_collapse_model_is_dephasing_in_the_pointer_basis_and_does_not_signal():
    sc = Scenario(bloch((1.0, 0.0, 0.0), "A"), protocols=[Protocol("A", ("A",))])
    model = CollapseModel({"A": 0.8})
    rho = average(model.branches(sc, [0.0, 1.25])[-1])
    assert abs(abs(rho.matrix[0, 1]) - 0.5 * math.exp(-0.8 * 1.25)) < 1e-12
    acts = {"idle": Protocol("A", ("A",)), "mx": Protocol("A", ("A",), operations=[(0.3, pauli_measurement("x"), "A", "m")])}
    res = AliceBobStudy(_pair(), acts, reference="idle", times=[0.0, 1.0], model=CollapseModel({"A": 2.0, "B": 2.0})).analyze()
    assert res["actions"]["mx"]["classification"]["max"]["d_bob"] < 1e-12
    with pytest.raises(ValueError):
        CollapseModel({"Q": 1.0}).scenario(_pair())
    assert grw_rate(1, 1e-10) < 1e-17 and abs(grw_rate(1e20, 1e-6) - 1e4) < 1e-6 * 1e4


def test_jump_unravelling_converges_to_gksl():
    sc = CollapseModel({"A": 1.5}).scenario(Scenario(bloch((1.0, 0.0, 0.0), "A"), protocols=[Protocol("A", ("A",))]))
    exact = run(sc, [0.0, 0.6]).states[-1]
    rho = unravel(sc, np.array([1.0, 1.0]) / math.sqrt(2), 0.6, 600, stream(5199, "unravel-test"), dt=2e-3)
    assert trace_distance(rho, exact.matrix) < 6 / math.sqrt(600)
    assert abs(np.trace(rho) - 1) < 1e-12


# --------------------------------------------------------------------------- hidden variables
def test_sphere_sampler_density():
    v = sphere(200_000, stream(5199, "sphere"), delta=0.5, u=(1.0, 0.0, 0.0))
    assert np.allclose(np.linalg.norm(v, axis=1), 1)
    assert abs(v[:, 0].mean() - 0.5 / 3) < 5 / math.sqrt(200_000)       # E[u.v] = delta / 3
    assert abs(v[:, 1].mean()) < 5 / math.sqrt(200_000)
    with pytest.raises(ValueError):
        sphere(10, stream(5199, "x"), delta=1.5)


def test_toner_bacon_equilibrium_singlet_and_nonequilibrium_signal():
    n = 300_000
    se = 1 / math.sqrt(n)
    a1, a2, b = (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)
    eq = TonerBacon(0.0)
    A, B = eq.outcomes(a1, b, n, stream(5199, "tb", 1))
    assert abs((A * B).mean() + 1) < 6 * se and abs(B.mean()) < 6 * se
    A, B = eq.outcomes(a2, b, n, stream(5199, "tb", 2))
    assert abs((A * B).mean()) < 6 * se and abs(B.mean()) < 6 * se
    ne = TonerBacon(0.8)
    b1 = ne.outcomes(a1, b, n, stream(5199, "tb", 3))[1].mean()
    b2 = ne.outcomes(a2, b, n, stream(5199, "tb", 4))[1].mean()
    assert abs(b1 - b2) > 10 * se                                     # Bob's marginal depends on Alice's axis
    assert "NON-EQUILIBRIUM" in ne.premises[-1]


# --------------------------------------------------------------------------- comparator and runner
def test_comparator_boxes_and_states():
    a, b = tsirelson_settings()
    box = scenario_box(StandardQM(), _pair(), a, b, 0.0, 0.5)
    assert abs(box.chsh() - 2 * math.sqrt(2)) < 1e-12 and box.is_no_signalling(1e-12)
    probe = scenario_box(NonlinearQM(0.3), _pair(), [(0, 0, 1), (1, 0, 1)], [(0, 1, 0), (1, 0, 0)], 0.0, 1.0)
    an = math.sin(math.pi / 4) * math.sin(0.6 * math.cos(math.pi / 4)) / 2
    assert abs(probe.signalling_a_to_b() - an) < 1e-9
    table = compare_boxes({"q": (box, 0.0), "nl": (probe, 0.0)})
    assert not table["q"]["signalling_a_to_b_beyond_noise"] and table["nl"]["signalling_a_to_b_beyond_noise"]
    acts = {"idle": Protocol("A", ("A",)), "m": Protocol("A", ("A",), operations=[(0.1, pauli_measurement((1, 0, 1)), "A", "m")])}
    res = compare_states(_pair(), acts, "idle", [0.0, 1.0], {"std": StandardQM(), "nl": NonlinearQM(0.3)})
    assert res["std"]["actions"]["m"]["category"] == "joint_only"
    assert res["nl"]["actions"]["m"]["category"] == "observer_changed_via_model_channel"
    assert res["nl"]["category"] == 3 and res["std"]["category"] == 1


def test_s4_config_and_guards(tmp_path):
    cfg = s4.load_config(s4.ROOT / "configs" / "qhkc_sim_s4.json")
    assert [p["id"] for p in cfg["predictions"]] == [f"Q{i}" for i in range(1, 9)]
    assert set(cfg["alice_bob"]["actions"]) <= set(s4.s3.alice_actions(cfg["_catalog"]))
    bad = {k: v for k, v in cfg.items() if k != "_catalog"} | {"seeds": [20261130]}
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError):
        s4.load_config(path)
    (tmp_path / "s4_results.json").write_text("{}", encoding="utf-8")
    assert s4.main(["--config", str(s4.ROOT / "configs" / "qhkc_sim_s4.json"), "--out", str(tmp_path)]) == 2
