"""Partly linked pairs: plan, analysis, decision rules; the circuit itself runs in .venv/ibm."""
import json

import numpy as np
import pytest

from holo_quant.qhkc_ibm import __main__ as program, partial, plan as planning

SX = np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]]) / 2


def small(pairs=4, jobs=1, rounds=30, seed=5389):
    return partial.make("t", "fake_kingston", [[10 * g + k for k in range(5)] for g in range(pairs)], jobs, rounds, seed)


def ideal(pairs, visible=0.9):
    """P(A, B) [pair, link, turn of A, direction of B, A, B] of sqrt(1 - q) |00> + sqrt(q) |11>, mixed with the product of its own marginals"""
    basis = [np.eye(2), np.array([[1, 1], [1, -1]]) / np.sqrt(2)]
    out = np.zeros((pairs, 3, 2, 2, 2, 2))
    for k, q in enumerate(partial.LINKS):
        for a in (0, 1):
            for b in (0, 1):
                p = np.abs(basis[a] @ np.diag(np.sqrt([1 - q, q])) @ basis[b].T) ** 2
                out[:, k, a, b] = visible * p + (1 - visible) * np.outer(p.sum(1), p.sum(0))
    return out


def run(test="none", size=0.0, seed=1, visible=0.9, draws=300, **k):
    plan, rng = small(**k), np.random.default_rng(seed)
    p = ideal(len(plan["paths"]), visible)
    return partial.analyse(plan, [partial.draw(plan, p, j, rng, test, size) for j in range(plan["jobs"])], list(range(plan["jobs"])), draws)


def test_plan_is_balanced_and_sealed():
    p = small()
    assert p["sha256"] == planning.digest(json.loads(json.dumps(p))) and p == small()
    kind, turn = np.array(p["kind"][0]), np.array(p["turn"][0])
    assert [int((kind == (k, b)).all(1).sum()) for k in range(3) for b in (0, 1)] == [64, 32] * 3
    for k in range(3):
        for b in (0, 1):
            assert np.all(turn[(kind == (k, b)).all(1)].mean(0) == 0.5)
    p["turn"][0][0][0] ^= 1
    with pytest.raises(ValueError):
        partial.analyse(p, [], [0])


def test_source_gives_the_wanted_share():
    rz = lambda t: np.diag([np.exp(-0.5j * t), np.exp(0.5j * t)])                             # noqa: E731
    for q in partial.LINKS:
        phi, beta = partial.source(q)
        v = rz(beta) @ SX @ rz(phi) @ SX @ np.array([1, 0])
        assert abs(np.vdot([np.sqrt(1 - q), np.sqrt(q)], v)) == pytest.approx(1)


def test_verdicts():
    assert run()["verdict"] == "nothing" and len(run()["linked"]) == 4
    r = run("answer", 0.02)
    assert r["verdict"] == "unexplained" and "ещё не открытие" in partial.report(small(), r)
    assert run("crosstalk", 0.02)["verdict"] == "crosstalk"
    assert run(visible=0.3)["verdict"] == "no linked pairs"


def test_agreement_without_any_effect_is_that_of_the_ideal_particles():
    s = run(visible=1.0)["shares"]
    for q in partial.LINKS:
        assert all(i["share"] == pytest.approx((1 - q) ** 2 + q ** 2, abs=0.01) for i in s[f"{q:g}"])


def test_joint_effect_of_both_turns_is_found():
    """The agreement changes only when exactly one of the two is turned (a postulated law: a control of the analysis)."""
    plan, rng = small(), np.random.default_rng(2)
    d = partial.draw(plan, ideal(4), 0, rng)
    t = 2 * np.array(plan["turn"][0]) - 1
    linked = (np.array(plan["kind"][0])[:, 0] > 0)[:, None, None]
    d["agree"] = d["agree"] + 0.04 * linked * t[:, :, None] * t[:, None, :]
    r = partial.analyse(plan, [d], [0], 300)
    assert r["verdict"] == "unexplained" and all(q["both_turns"][0] == pytest.approx(0.04, abs=0.01) for q in r["partly linked"]["places"])


def test_false_alarms():
    p = np.array([run(seed=100 + k, pairs=3, draws=200)["partly linked"]["p"] for k in range(60)])
    assert (p < 0.01).sum() <= 3 and 0.3 < p.mean() < 0.7


def test_circuit_b_does_not_depend_on_the_turn():
    pytest.importorskip("qiskit_aer")
    from qiskit_ibm_runtime.utils.utils import is_isa_circuit

    clean = partial.exact({"paths": [[0, 1, 2, 3, 4]]})
    assert np.allclose(clean[0], ideal(1, 1.0)[0], atol=1e-6)
    device = program.fake_device("fake_kingston")
    paths = planning.choose_paths(device.coupling_map.get_edges(), program.errors(device), 2)
    noisy = partial.exact({"paths": paths}, device).sum(-2)                                  # B alone [pair, link, turn, direction, B]
    assert np.abs(noisy[:, :, 0] - noisy[:, :, 1]).max() < 1e-6
    circuit, par = partial.build(partial.make("t", "x", paths, 1, 10, 1), device.num_qubits, 2)
    assert not is_isa_circuit(circuit, device.target) and len(par) == 4 + 2 * 2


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
    for k in range(3):
        for b in (0, 1):
            m = (kind == (k, b)).all(1)
            z = want[0, k, 0, b].sum(0) @ [1, -1]
            assert np.allclose(d["agree"][m][:, [0, 1], [0, 1]].mean(0), z, atol=0.04) and np.allclose(d["agree"][m, 0, 1].mean(), z ** 2, atol=0.04)
            for g in (0, 1):
                for t in (0, 1):
                    p = want[0, k, t, b]
                    assert d["link"][m & (turn[:, g] == t), g].mean() == pytest.approx(p[0, 0] + p[1, 1] - p[0, 1] - p[1, 0], abs=0.08), (k, b, g, t)


def test_a_plan_for_the_simulator_is_never_sent(tmp_path, monkeypatch):
    monkeypatch.setattr(program, "ROOT", tmp_path)
    (tmp_path / "t").mkdir()
    (tmp_path / "t" / "plan.json").write_text(json.dumps(small()), encoding="utf-8")
    pytest.importorskip("qiskit_ibm_runtime")
    monkeypatch.setattr(program, "service", lambda: pytest.fail("the account must not be opened"))
    with pytest.raises(SystemExit, match="симулятора"):
        partial.cmd_submit(type("A", (), {"name": "t"}))
