"""One A linked with two B: plan, analysis, decision rules; the circuit itself runs in .venv/ibm."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from holo_quant.qhkc_ibm import __main__ as program, journal, keyed, plan as planning, trio


def small(triples=4, jobs=1, rounds=40, seed=5392):
    return trio.make("t", "fake_kingston", [[10 * g + k for k in range(5)] for g in range(triples)], jobs, rounds, seed)


def ideal(triples, visible=0.95):
    """P(A, B1, B2) [triple, linked, direction of B, turn of A, A, B1, B2]"""
    basis = [np.eye(2), np.array([[1, 1], [1, -1]]) / np.sqrt(2)]
    out = np.zeros((triples, 2, 2, 2, 2, 2, 2))
    for e, d, t in np.ndindex(2, 2, 2):
        state = np.zeros((2, 2, 2))
        state[0, 0, 0] = 1
        if e:
            state[0, 0, 0] = state[1, 1, 1] = np.sqrt(0.5)
        p = np.einsum("abc,xa,yb,zc->xyz", state, basis[t], basis[d], basis[d]) ** 2
        out[:, e, d, t] = visible * p + (1 - visible) / 8
    return out


def run(test="none", size=0.0, seed=1, visible=0.95, draws=600, **k):
    plan, rng = small(**k), np.random.default_rng(seed)
    p = ideal(len(plan["paths"]), visible)
    return trio.analyse(plan, [trio.draw(plan, p, j, rng, test, size) for j in range(plan["jobs"])], list(range(plan["jobs"])), draws)


def test_plan_is_balanced_and_sealed():
    p = small()
    assert p["sha256"] == planning.digest(json.loads(json.dumps(p))) and p == small()
    cells = np.array(p["cells"][0])
    assert sum(trio.CELLS.values()) == trio.SLOTS
    for g in range(4):
        assert all((cells[:, g] == k).all(1).sum() == n for k, n in trio.CELLS.items())
    assert trio.reading().sum() == trio.REPEATS // 2 and np.array_equal(trio.reading(), trio.reading())
    p["cells"][0][0][0][0] ^= 1
    with pytest.raises(ValueError):
        trio.analyse(p, [], [0])


def test_verdicts():
    r = run()
    assert r["verdict"] == "nothing" and len(r["linked"]) == 4
    r = run("turn", 0.02)
    assert r["verdict"] == "turn" and r["with a link"]["not read"]["effect"][0] == pytest.approx(0.02, abs=0.004) and "ещё не открытие" in trio.report(small(), r)
    assert run("read", 0.02)["verdict"] == "read" and run("crosstalk", 0.02)["verdict"] == "crosstalk"
    assert run(visible=0.5)["verdict"] == "no linked triples"


def test_the_link_between_both_b_is_seen_only_after_sorting():
    rows = {(i["linked"], i["turn_A"]): i for i in run(visible=1.0)["table"] if i["direction_B"] == 90}
    assert rows[1, 90]["equal_if_A"] == [1.0, 0.0] and rows[1, 0]["equal_if_A"] == pytest.approx([0.5, 0.5], abs=0.02)
    assert all(i[q]["equal"][0] == pytest.approx(0.5, abs=0.01) for i in rows.values() for q in trio.QUESTIONS)


def test_a_link_of_only_two_is_not_accepted():
    """A and B1 fully linked, B2 on its own: the number stays below 3/2."""
    plan = small()
    p = ideal(4, 1.0)
    p[:, 1] = p[:, 1].sum(-1, keepdims=True) / 2
    r = trio.analyse(plan, [trio.draw(plan, p, 0, np.random.default_rng(1))], [0], 50)
    assert r["verdict"] == "no linked triples"


def test_false_alarms():
    p = []
    for k in range(60):
        plan = small(triples=3, rounds=10, seed=300 + k)
        r = trio.test(plan, [trio.draw(plan, ideal(3), 0, np.random.default_rng(400 + k))], [0], [0, 1, 2], 1, 400, k)
        p.append(min(r[q]["p"] for q in trio.QUESTIONS))
    assert (np.array(p) < 0.01).sum() <= 3 and np.mean(p) > 0.4


def test_circuit_gives_the_state_and_no_channel():
    pytest.importorskip("qiskit_aer")
    from qiskit_ibm_runtime.utils.utils import is_isa_circuit

    assert np.allclose(trio.exact({"paths": [[0, 1, 2, 3, 4]]})[0], ideal(1, 1.0)[0], atol=1e-6)
    device = program.fake_device("fake_kingston")
    paths = planning.choose_paths(device.coupling_map.get_edges(), program.errors(device), 2)
    both = trio.exact({"paths": paths}, device).sum(-3)                                      # B1, B2 with A not looked at [triple, linked, direction, turn, B1, B2]
    assert np.abs(both[:, :, :, 0] - both[:, :, :, 1]).max() < 1e-3
    circuit, par = trio.build({"paths": paths}, device.num_qubits, device.target, 4)
    assert not is_isa_circuit(circuit, device.target) and len(par) == 12


def test_whole_way_with_a_simulated_processor(tmp_path, monkeypatch):
    runtime = pytest.importorskip("qiskit_ibm_runtime")
    pytest.importorskip("qiskit_aer")
    from qiskit_aer import AerSimulator

    target, repeats, rounds = program.fake_device("fake_kingston").target, 4, 60
    plan = trio.make("t", "x", [[0, 1, 2, 3, 4]], 1, rounds, 3)
    circuit, par = trio.build(plan, 5, target, repeats)
    x = runtime.SamplerV2(mode=AerSimulator(seed_simulator=5)).run([(circuit, keyed.bind(circuit, par, trio.values(plan, 0)), rounds)]).result()[0].data
    d, cells = trio.reduce(x.b.array, x.a.array, 1, repeats), np.array(plan["cells"][0])[:, 0]
    want = ideal(1, 1.0)[0]
    for e, link, t in trio.CELLS:
        m = (cells == (e, link, t)).all(1)
        three, two = d["read"][m, 0].sum(0), d["not read"][m, 0].sum(0)
        assert three.sum() == two.sum() == m.sum() * rounds * 2
        assert np.allclose(three / three.sum(), want[e, link, t].ravel(), atol=0.05) and np.allclose(two / two.sum(), want[e, link, t].sum(0).ravel(), atol=0.05)


def test_sending_records_everything_and_asks_first(tmp_path, monkeypatch):
    runtime = pytest.importorskip("qiskit_ibm_runtime")
    device, sent = program.fake_device("fake_kingston"), []
    monkeypatch.setattr(program, "ROOT", tmp_path)
    monkeypatch.setattr(journal, "committed", lambda: None)
    plan = trio.make("t", "ibm_test", [[0, 1, 2, 3, 4]], 2, 10, 3)
    plan["job_seconds"] = 5.0
    plan["sha256"] = planning.digest(plan)
    keyed.store(plan)

    class Sampler:
        def __init__(self, mode):
            self.options = SimpleNamespace(execution=SimpleNamespace(), dynamical_decoupling=SimpleNamespace(), twirling=SimpleNamespace())

        def run(self, pubs):
            sent.append(pubs)
            return SimpleNamespace(job_id=lambda: "SECRET")

    account = SimpleNamespace(instances=lambda: [{"crn": "x", "plan": "open"}], active_instance=lambda: "x", usage=lambda: {"usage_remaining_seconds": 60}, backend=lambda name: device)
    monkeypatch.setattr(runtime, "SamplerV2", Sampler)
    monkeypatch.setattr(program, "service", lambda: account)
    monkeypatch.setattr("builtins.input", lambda _: "нет")
    with pytest.raises(SystemExit):
        trio.cmd_submit(SimpleNamespace(name="t", jobs=1))
    assert not sent
    monkeypatch.setattr("builtins.input", lambda _: "да")
    trio.cmd_submit(SimpleNamespace(name="t", jobs=1))
    trio.cmd_submit(SimpleNamespace(name="t", jobs=5))
    with pytest.raises(SystemExit, match="Уже"):
        trio.cmd_submit(SimpleNamespace(name="t", jobs=1))
    assert len(sent) == 2 and [x["event"] for x in journal.lines(tmp_path / "t")] == ["plan"] + ["sending", "sent"] * 2 and journal.check(tmp_path / "t") == []
    assert "SECRET" not in (tmp_path / "t" / journal.NAME).read_text(encoding="utf-8")
    with pytest.raises(SystemExit):                                                          # nothing is finished
        trio.cmd_analyse(SimpleNamespace(name="t"))
