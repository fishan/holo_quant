"""Map of time: plan, analysis, decision rules; the circuit itself runs in .venv/ibm."""
import itertools
import json

import numpy as np
import pytest

from holo_quant.qhkc_ibm import __main__ as program, keyed, plan as planning, timemap


def small(groups=4, jobs=1, rounds=300, seed=5397):
    return timemap.make("t", "fake_kingston", [[10 * g + k for k in range(5 + g % 2)] for g in range(groups)], jobs, rounds, seed)


def ideal(groups, visible=0.95):
    """P(A1 + 2 A2, B1, B2, coin) [group, action, link, 4, 2, 2, 2]; even groups are two pairs, odd ones a triple"""
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    out = np.zeros((groups, timemap.PROOF + 1, 2, 4, 2, 2, 2))
    for action in range(timemap.PROOF + 1):
        for link, coin in np.ndindex(2, 2):
            pair, triple = np.diag([1.0, 0.0]), np.zeros((2, 2, 2))
            triple[0, 0, 0] = 1
            if link:
                pair, triple[0, 0, 0], triple[1, 1, 1] = np.eye(2) / np.sqrt(2), np.sqrt(0.5), np.sqrt(0.5)
            once = action == timemap.PROOF or timemap.ACTIONS[action][0] == "moment"
            a, b = h if coin and once else np.eye(2), np.eye(2) if action == timemap.PROOF else h
            one, three = (a @ pair @ b.T) ** 2, np.einsum("abc,xa,yb,zc->xyz", triple, a, b, b) ** 2
            two = np.einsum("ab,cd->cabd", one, one).reshape(4, 2, 2)
            for g in range(groups):
                p, n = (three, 2) if g % 2 else (two, 4)
                out[g, action, link, :n, ..., coin] = (visible * p + (1 - visible) / (4 * n)) / 2
    return out


def run(test="none", size=0.0, seed=1, visible=0.95, **k):
    plan, rng = small(**k), np.random.default_rng(seed)
    p = ideal(len(plan["groups"]), visible)
    return timemap.analyse(plan, [timemap.count(plan, j, timemap.draw(plan, p, j, rng, test, size)) for j in range(plan["jobs"])], list(range(plan["jobs"])))


def test_plan_is_balanced_and_sealed():
    p = small()
    link = np.array(p["link"][0])
    assert p["sha256"] == planning.digest(json.loads(json.dumps(p))) and p == small()
    assert link.shape == (timemap.SLOTS, 26, 4) and np.all(link.sum(0) == timemap.SLOTS * 2 // 3)
    assert sorted(timemap.STEPS) == [(a, b) for a in range(13) for b in (False, True)] and len(timemap.WORDS) == 12


def test_groups_do_not_touch():
    edges = [(q, q + 1) for q in range(39) if q % 10 != 9] + [(q, q + 10) for q in range(30)]
    near = {frozenset(e) for e in edges}
    groups = timemap.choose(edges, {q: 0.01 for q in range(40)}, 9)
    assert len(groups) >= 2
    assert {len(g) for g in groups} == {5, 6}
    for g in groups:
        assert all(frozenset(e) in near for e in zip(g[:4], g[1:5])) and (len(g) == 5 or frozenset((g[5], g[2])) in near)
    assert not any(frozenset((u, v)) in near or u == v for i, g in enumerate(groups) for o in groups[:i] for u in g for v in o)


def test_verdicts():
    r = run()
    assert r["verdict"] == r["verdict_clumps"] == "nothing" and len(r["linked"]) == 4 and [len(v) for v in r["map"]["with a link"].values()] == [24, 24]
    for test, size, actions in (("before", 0.05, {0}), ("after", 0.05, {3, 4, 5}), ("hold", 0.06, {8}), ("swing", 0.06, {11})):
        r = run(test, size)
        best = min(sum(r["map"]["with a link"].values(), []), key=lambda i: min(i["p"]))
        assert r["verdict"] == "unexplained" and best["action"] in actions and best["effect"][0] > 0, test
    assert run("crosstalk", 0.06)["verdict"] == "crosstalk" and run(visible=0.45)["verdict"] == "no link"


def test_a_correlation_of_unknown_kind_is_found():
    r = run("clumps", 0.1)
    assert r["verdict_clumps"] == "unexplained" and r["clumps"]["with a link"]["neighbours"]["p"] < 0.01 and r["verdict"] == "nothing"
    r = run("together", 0.4)
    assert r["verdict_clumps"] == "unexplained" and r["clumps"]["with a link"]["between groups"]["p"] < 0.01 and r["verdict"] == "nothing"


def test_false_alarms():
    r = [run(seed=500 + k, rounds=30, groups=3) for k in range(50)]
    assert sum(x["verdict"] != "nothing" for x in r) <= 3 and sum(x["verdict_clumps"] != "nothing" for x in r) <= 3


def test_circuit_gives_the_states_and_no_channel():
    pytest.importorskip("qiskit_aer")
    from qiskit_ibm_runtime.utils.utils import is_isa_circuit

    assert np.allclose(timemap.exact({"groups": [[0, 1, 2, 3, 4], [0, 1, 2, 3, 4, 5]]}), ideal(2, 1.0), atol=1e-6)
    device = program.fake_device("fake_kingston")
    groups = timemap.choose(list(device.coupling_map.get_edges()), program.errors(device), 2)
    p = timemap.exact({"groups": groups}, device).sum(3)                                      # A not looked at [group, action, link, B1, B2, coin]
    p = p / p.sum((-3, -2), keepdims=True)
    assert np.abs(p[..., 0] - p[..., 1])[:, :timemap.PROOF].max() < 3e-3
    circuit, par = timemap.build({"groups": groups}, device.num_qubits, device.target)
    assert not is_isa_circuit(circuit, device.target) and len(par) == 104


def test_every_waiting_is_written_out():
    """B is read 4 us before the coin is tossed, together with the turn, or exactly so long after it."""
    pytest.importorskip("qiskit_aer")
    device = program.fake_device("fake_kingston")
    target, groups = device.target, timemap.choose(list(device.coupling_map.get_edges()), program.errors(device), 2)
    for group, (action, want) in itertools.product(groups, ((0, -4e-6), (1, 0.0), (3, 2e-6), (4, 10e-6), (5, 40e-6))):
        c, par = timemap.build({"groups": [group]}, device.num_qubits, target, [(action, True)])
        now, act, read = {q: 0 for q in group}, [], None
        for i in c.data:
            q = [c.find_bit(x).index for x in i.qubits]
            if i.operation.name == "barrier":
                assert len({now[x] for x in q}) == 1                                          # all particles have come to the same moment without the help of the scheduler
                continue
            if i.operation.name == "cz" and timemap.particles(group)[2] in q:
                act.append(now[q[0]])
            if i.operation.name == "measure" and q[0] == group[0]:
                read = now[q[0]]
            length = i.operation.duration if i.operation.name == "delay" else 0 if i.operation.name == "rz" else round(target[i.operation.name][tuple(q)].duration / target.dt)
            for x in q:
                now[x] += length
        assert (read - act[0]) * target.dt == pytest.approx(want, abs=0.5e-6), action              # from the beginning of the turn, which lasts up to 0.3 us


@pytest.mark.parametrize("size", (5, 6))
def test_records_are_read_in_the_right_order(monkeypatch, size):
    runtime = pytest.importorskip("qiskit_ibm_runtime")
    pytest.importorskip("qiskit_aer")
    from qiskit_aer import AerSimulator

    monkeypatch.setattr(timemap, "STEPS", [(3, True), (timemap.PROOF, True), (0, False), (2, True), (6, False), (9, True)])
    target, rounds, want = program.fake_device("fake_kingston").target, 60, ideal(2, 1.0)[size - 5]
    plan = timemap.make("t", "x", [list(range(size))], 1, rounds, 3)
    monkeypatch.setattr(timemap.Clock, "length", lambda self, name, qubits: 0 if name == "rz" else 128)      # the six qubits here are not a chain of the real chip
    c, par = timemap.build(plan, size, target)
    x = runtime.SamplerV2(mode=AerSimulator(method="statevector", seed_simulator=5)).run([(c, keyed.bind(c, par, timemap.values(plan, 0)), rounds)]).result()[0].data
    n = timemap.count(plan, 0, timemap.unpack({k: getattr(x, k).array for k in "bak"}, 1))["n"]
    for r, (action, _) in enumerate(timemap.STEPS):
        for link in (0, 1):
            got = n[r, 0, link] / n[r, 0, link].sum()                                        # [coin, A1 + 2 A2, B1, same]
            p = np.stack([np.stack([want[action, link, :, 0, 1], want[action, link, :, 0, 0]], -2), np.stack([want[action, link, :, 1, 0], want[action, link, :, 1, 1]], -2)], 1)      # [A, B1, same, coin]
            assert np.allclose(got, p.transpose(3, 0, 1, 2), atol=0.06), (action, link)
