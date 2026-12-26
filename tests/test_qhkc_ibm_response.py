"""Forced states and waiting time: plan, analysis, decision rules; the circuit itself runs in .venv/ibm."""
import json

import numpy as np
import pytest

from holo_quant.qhkc_ibm import __main__ as program, plan as planning, response


def small(pairs=4, jobs=2, shots=150, seed=5387):
    return response.make("t", "fake_kingston", [[10 * g + k for k in range(5)] for g in range(pairs)], jobs, shots, seed)


def ideal(pairs, visible=0.85):
    """P(A, B) [pair, entangled, action, direction, A, B] of the state (|00> + |11>) / sqrt 2: E(x, x) = E(z, z) = 1, E(y, y) = -1."""
    out = np.zeros((pairs, 2, 4, 3, 2, 2))
    mirror = np.array([1, -1, 1])
    for a, name in enumerate(response.ACTIONS):
        for b in range(3):
            e = visible * (np.array(response.AXES["tilted" if name == "tilted" else "z"]) * mirror)[b]
            out[:, 1, a, b] = [[0.5, 0.5], [0, 0]] if name == "leave" else np.array([[1 + e, 1 - e], [1 - e, 1 + e]]) / 4
            q = 0.97 if b == 2 else 0.5
            out[:, 0, a, b] = [[q, 1 - q], [0, 0]]
    return out


def run(test="none", size=0.0, seed=1, visible=0.85, **k):
    plan, rng = small(**k), np.random.default_rng(seed)
    p = ideal(len(plan["paths"]), visible)
    return response.analyse(plan, np.array([response.draw(plan, p, j, rng, test, size) for j in range(plan["jobs"])]), list(range(plan["jobs"])))


def test_plan_is_balanced_and_sealed():
    p = small()
    assert p["sha256"] == planning.digest(json.loads(json.dumps(p))) and p == small()
    c, w = np.array(p["cells"]), np.array(p["wait"])
    for k in range(3):
        x = c[w == k]                                                                        # [repetition, pair, 3]
        for g in range(4):
            n = [[((x[:, g] == (e, a, b)).all(-1)).sum() for a in range(4) for b in range(3)] for e in (1, 0)]
            assert set(n[0]) == {40} and set(n[1]) == {20}


def test_verdicts():
    assert set(run()["verdict"].values()) == {"nothing"}
    r = run("force", 0.02)
    assert r["verdict"]["force"] == "unexplained" and r["verdict"]["basis"] == "nothing"
    r = run("basis", 0.06)
    assert r["verdict"]["basis"] == "unexplained" and r["verdict"]["force"] == "nothing"
    assert run("crosstalk", 0.02)["verdict"]["force"] == "crosstalk"
    r = run(visible=0.4)
    assert r["entangled"] == [] and set(r["verdict"].values()) == {"no entangled pair"}
    assert "ещё не открытие" in response.report(small(), run("force", 0.02))


def test_false_alarms():
    p = np.array([[run(seed=100 + k, pairs=3, jobs=1)["entangled_arm"][c]["p"] for c in response.CONTRASTS] for k in range(60)])
    assert (p.min(1) < 0.01).sum() <= 3 and p.min() > 1e-5


def test_every_axis_needs_the_same_two_pulses():
    assert all(len(response.phases(a)) == 2 for a in response.AXES)


def nonlinear(axis, angle):
    """Mean Bloch vector of B when A is measured along ``axis`` and B then turns about z by angle x its own <z>, with two flips about x at 1/4 and 3/4 of the time (a postulated law: a control)."""
    total = np.zeros(3)
    for sign in (1, -1):
        v = sign * np.array(axis, float) * (1, -1, 1)
        for part, flip in ((0.25, True), (0.5, True), (0.25, False)):
            t = angle * part * v[2]
            v = np.array([v[0] * np.cos(t) - v[1] * np.sin(t), v[0] * np.sin(t) + v[1] * np.cos(t), v[2]])
            if flip:
                v = v * (1, -1, -1)
        total += v / 2
    return total


def test_the_scheme_would_hear_gisins_telephone():
    assert np.allclose(nonlinear(response.AXES["z"], 0.5), 0) and np.allclose(nonlinear(response.AXES["x"], 0.5), 0)
    assert np.abs(nonlinear(response.AXES["tilted"], 0.5)[:2]).max() > 0.1 and np.allclose(nonlinear(response.AXES["tilted"], 0.0), 0)


def test_circuit_gives_the_expected_correlations_and_no_channel():
    pytest.importorskip("qiskit_aer")
    from qiskit_ibm_runtime.utils.utils import is_isa_circuit

    device = program.fake_device("fake_kingston")
    p, short = response.full({"paths": [[0, 1, 2, 3, 4]]}), response.exact({"paths": [[0, 1, 2, 3, 4]]})
    assert np.all(np.abs(p - short) < 0.04) and np.allclose(short[0, 1], ideal(1, 1.0)[0, 1], atol=1e-6)
    b = p[0, :].sum(-2)
    assert np.all(np.abs(b - b.mean(1, keepdims=True)) < 0.04)                               # B alone: the same after every action
    plan = response.make("t", "x", planning.choose_paths(device.coupling_map.get_edges(), program.errors(device), 3), 1, 10, 1)
    assert not is_isa_circuit(response.build(plan, 0, 0, device.num_qubits, device.target), device.target)


def test_records_are_read_in_the_right_order():
    pytest.importorskip("qiskit_aer")
    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime import SamplerV2

    plan, target = response.make("t", "x", [[0, 1, 2, 3, 4]], 1, 10, 3), program.fake_device("fake_kingston").target
    c = response.build(plan, 0, 0, 5, target)
    x = SamplerV2(mode=AerSimulator(seed_simulator=5)).run([c], shots=600).result()[0].data
    n, want = response.reduce(x.b.array, x.a.array, 1), ideal(1, 1.0)
    want[:, 0, :, 2] = [[1, 0], [0, 0]]
    for r, (e, a, b) in enumerate(np.array(plan["cells"][0][0])[:, 0]):
        got = n[r, 0] / 600
        if e or a == 0:
            assert np.all(np.abs(got - want[0, e, a, b]) < 0.09), (r, e, a, b)
        assert np.all(np.abs(got.sum(0) - want[0, e, a, b].sum(0)) < 0.09)
