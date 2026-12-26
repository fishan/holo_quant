"""Partly linked pairs born in a common position: plan, analysis, decision rules; the circuit itself runs in .venv/ibm."""
import json

import numpy as np
import pytest

from holo_quant.qhkc_ibm import __main__ as program, partial, plan as planning

SX = np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]]) / 2


def small(pairs=4, jobs=1, rounds=30, seed=5389):
    return partial.make("t", "fake_kingston", [[10 * g + k for k in range(5)] for g in range(pairs)], jobs, rounds, seed)


def ideal(pairs, visible=0.9):
    """P(A, B) [pair, link, position of birth, turn of A, direction of B, A, B] of sqrt(1 - q) |00> + sqrt(q) |11> turned as a whole, mixed with the product of its own marginals"""
    basis = [np.eye(2), np.array([[1, 1], [1, -1]]) / np.sqrt(2)]
    birth = [np.eye(2), np.array([[1, -1], [1, 1]]) / np.sqrt(2)]
    out = np.zeros((pairs, 3, 2, 2, 2, 2, 2))
    for k, q in enumerate(partial.LINKS):
        for o, a, b in np.ndindex(2, 2, 2):
            p = np.abs(basis[a] @ birth[o] @ np.diag(np.sqrt([1 - q, q])) @ birth[o].T @ basis[b].T) ** 2
            out[:, k, o, a, b] = visible * p + (1 - visible) * np.outer(p.sum(1), p.sum(0))
    return out


def run(test="none", size=0.0, seed=1, visible=0.9, draws=400, **k):
    plan, rng = small(**k), np.random.default_rng(seed)
    p = ideal(len(plan["paths"]), visible)
    return partial.analyse(plan, [partial.draw(plan, p, j, rng, test, size) for j in range(plan["jobs"])], list(range(plan["jobs"])), draws)


def test_plan_is_balanced_and_sealed():
    p = small()
    assert p["sha256"] == planning.digest(json.loads(json.dumps(p))) and p == small()
    kind, turn = np.array(p["kind"][0]), np.array(p["turn"][0])
    for one in partial.KINDS:
        m = (kind == one).all(1)
        assert m.sum() == partial.EACH and np.all(turn[m].mean(0) == 0.5)
    p["turn"][0][0][0] ^= 1
    with pytest.raises(ValueError):
        partial.analyse(p, [], [0])


def test_repetitions_are_divided_into_two_groups():
    after, birth = partial.groups()
    assert len(after) == 29 and len(birth) == 10 and sorted(after + birth) == list(range(partial.REPEATS - 1)) and not partial.early(partial.REPEATS - 1)


def test_source_gives_the_wanted_share():
    rz = lambda t: np.diag([np.exp(-0.5j * t), np.exp(0.5j * t)])                             # noqa: E731
    for q in partial.LINKS:
        phi, beta = partial.source(q)
        v = rz(beta) @ SX @ rz(phi) @ SX @ np.array([1, 0])
        assert abs(np.vdot([np.sqrt(1 - q), np.sqrt(q)], v)) == pytest.approx(1)


def test_verdicts():
    r = run()
    assert r["verdict"] == "nothing" and len(r["linked"]) == 4
    r = run("match", 0.02)
    assert r["verdict"] == "match" and "ещё не открытие" in partial.report(small(), r)
    assert all(q["one"][0] < 0 for q in r["partly linked"]["match"]["places"]) and r["shares"]["0.1"]["change"][0] < 0
    r = run("turn", 0.02)
    assert r["verdict"] == "turn" and all(q["one"][0] < 0 for q in r["partly linked"]["turn"]["places"])
    assert run("crosstalk", 0.02)["verdict"] == "crosstalk"
    assert run(visible=0.3)["verdict"] == "no linked pairs"


def test_agreement_without_any_effect_is_that_of_the_ideal_particles():
    s = run(visible=1.0)["shares"]
    for q in partial.LINKS:
        assert all(i == pytest.approx((1 - q) ** 2 + q ** 2, abs=0.01) for i in (s[f"{q:g}"]["birth"], *s[f"{q:g}"]["after"]))


def test_joint_effect_and_the_control_before_the_turn():
    """The agreement depends only on whether both A do the same (a postulated law: a control of the analysis)."""
    plan, rng = small(), np.random.default_rng(2)
    d = partial.draw(plan, ideal(4), 0, rng)
    t = 2 * np.array(plan["turn"][0]) - 1
    extra = 0.04 * (np.array(plan["kind"][0])[:, 0] > 0)[:, None, None] * t[:, :, None] * t[:, None, :]
    r = partial.analyse(plan, [{**d, "after": d["after"] + extra}], [0], 400)
    assert r["verdict"] == "match" and all(q["both"][0] == pytest.approx(0.04, abs=0.01) for q in r["partly linked"]["match"]["places"])
    r = partial.analyse(plan, [{**d, "after": d["after"] + extra, "birth": d["birth"] + extra}], [0], 400)
    assert r["verdict"] == "crosstalk"                                                       # what is there before the turn cannot be its effect


def test_false_alarms():
    p = []
    for k in range(60):
        plan = small(pairs=3, rounds=10, seed=200 + k)
        r = partial.test(plan, [partial.draw(plan, ideal(3), 0, np.random.default_rng(100 + k))], [0], [0, 1, 2], (1, 2), draws=200, seed=k)
        p.append(min(r["match"]["p"], r["turn"]["p"]))
    assert (np.array(p) < 0.01).sum() <= 3 and np.mean(p) > 0.4


def test_circuit_b_does_not_depend_on_the_turn():
    pytest.importorskip("qiskit_aer")
    from qiskit_ibm_runtime.utils.utils import is_isa_circuit

    clean = partial.exact({"paths": [[0, 1, 2, 3, 4]]})
    assert np.allclose(clean[0], ideal(1, 1.0)[0], atol=1e-6)
    device = program.fake_device("fake_kingston")
    paths = planning.choose_paths(device.coupling_map.get_edges(), program.errors(device), 2)
    noisy = partial.exact({"paths": paths}, device).sum(-2)                                  # B alone [pair, link, birth, turn, direction, B]
    assert np.abs(noisy[:, :, :, 0] - noisy[:, :, :, 1]).max() < 1e-6
    circuit, par = partial.build(partial.make("t", "x", paths, 1, 10, 1), device.num_qubits, 3)
    assert not is_isa_circuit(circuit, device.target) and len(par) == 7 + 2 * 2


def test_at_birth_b_is_read_before_a_is_turned():
    pytest.importorskip("qiskit")
    circuit, par = partial.build({"paths": [[0, 1, 2]]}, 3, 3)
    alice, seen, order = set(par[7:]), 0, []
    for i in circuit.data:
        if i.operation.name == "measure" and circuit.find_bit(i.qubits[0]).index == 2:
            order.append(("read", seen))
        elif i.operation.name == "rz" and set(getattr(i.operation.params[0], "parameters", ())) & alice:
            seen += 1
    assert order == [("read", 2), ("read", 2), ("read", 6)]                                  # two phases per turn: the second reading comes before the second turn


def test_records_are_read_in_the_right_order():
    pytest.importorskip("qiskit_aer")
    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime import SamplerV2

    from holo_quant.qhkc_ibm import keyed

    plan, repeats = partial.make("t", "x", [[0, 1, 2], [3, 4, 5]], 1, 200, 7), 3
    circuit, par = partial.build(plan, 6, repeats)
    table = keyed.bind(circuit, par, partial.values(plan, 0))
    x = SamplerV2(mode=AerSimulator(method="statevector", seed_simulator=5)).run([(circuit, table, 200)]).result()[0].data
    d, want = partial.reduce(x.b.array, x.a.array, 2, repeats), ideal(2, 1.0)
    kind, turn = np.array(plan["kind"][0]), np.array(plan["turn"][0])
    for k, birth in np.ndindex(3, 2):
        m = (kind[:, :2] == (k, birth)).all(1)
        z = want[0, k, birth, 0, birth].sum(0) @ [1, -1]
        for name in ("after", "birth"):
            assert np.allclose(d[name][m][:, [0, 1], [0, 1]].mean(0), z, atol=0.04) and d[name][m, 0, 1].mean() == pytest.approx(z ** 2, abs=0.04)
        for g, t, last in np.ndindex(2, 2, 2):
            p = want[0, k, birth, t, last]
            assert d["link"][m & (turn[:, g] == t) & (kind[:, 2] == last), g].mean() == pytest.approx(p[0, 0] + p[1, 1] - p[0, 1] - p[1, 0], abs=0.1), (k, birth, g, t, last)


def test_a_plan_for_the_simulator_is_never_sent(tmp_path, monkeypatch):
    monkeypatch.setattr(program, "ROOT", tmp_path)
    (tmp_path / "t").mkdir()
    (tmp_path / "t" / "plan.json").write_text(json.dumps(small()), encoding="utf-8")
    pytest.importorskip("qiskit_ibm_runtime")
    monkeypatch.setattr(program, "service", lambda: pytest.fail("the account must not be opened"))
    with pytest.raises(SystemExit, match="симулятора"):
        partial.cmd_submit(type("A", (), {"name": "t"}))


def test_table_separates_a_link_between_b1_and_b2_from_their_common_tilt():
    plan, rng = small(), np.random.default_rng(3)
    d = partial.draw(plan, ideal(4, 1.0), 0, rng)
    rows = partial.table(plan, [d], [0], [0, 1, 2, 3])
    assert len(rows) == 12
    for r in rows:
        assert r["mean_B"][0][0][0] == pytest.approx(1 - 2 * r["link"], abs=0.03) and abs(r["excess_all"][0]) < 0.01      # tilted alike, not linked with each other
    d["after"] = d["after"] + 0.05 * (1 - np.eye(4))
    assert all(r["excess_all"][0] == pytest.approx(0.05 * (r["reading"] == "after"), abs=0.01) for r in partial.table(plan, [d], [0], [0, 1, 2, 3]))
