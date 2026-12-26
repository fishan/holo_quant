"""Separate pairs born in a turned position on IQM's chip: plan, circuits, records, verdicts; the circuits run in .venv/iqm."""
import json
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from holo_quant.qhkc_ibm import journal, plan as planning
from holo_quant.qhkc_iqm import pairs, trio

FIVE = [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]


def ideal(n, visible=0.93):
    """P(A, B) [pair, link, birth, direction, angle, A, B]"""
    at = lambda x: np.array([[np.cos(np.radians(x / 2)), np.sin(np.radians(x / 2))], [-np.sin(np.radians(x / 2)), np.cos(np.radians(x / 2))]])      # noqa: E731
    out = np.zeros((n, 2, 2, 2, 4, 2, 2))
    for link, b, d, a in np.ndindex(2, 2, 2, 4):
        state = np.diag([1.0, 0.0]) if link == 0 else np.diag([0.75 ** 0.5, 0.5])
        out[:, link, b, d, a] = visible * (at(pairs.ANGLES[a] - 90 * b) @ state @ at(90 * d - 90 * b).T) ** 2 + (1 - visible) / 4
    return out


def test_plan_is_balanced_and_sealed():
    p = pairs.make("t", "fake_garnet", FIVE, 2, 10, 7)
    assert p["sha256"] == planning.digest(json.loads(json.dumps(p))) and p == pairs.make("t", "fake_garnet", FIVE, 2, 10, 7) and pairs.CIRCUITS == 240
    for cells in p["cells"]:
        assert sorted(cells) == sorted(pairs.CELLS.tolist()) and cells != pairs.CELLS.tolist()


def test_pairs_do_not_touch():
    edges = [(q, q + 1) for q in range(19) if q % 5 != 4] + [(q, q + 5) for q in range(15)]
    cost = {q: 0.01 * q for q in range(20)}
    found, near = pairs.choose(edges, cost, 10), {frozenset(e) for e in edges}
    assert len(found) >= 5 and all(frozenset(p) in near and cost[p[0]] >= cost[p[1]] for p in found)
    assert not any(frozenset((x, y)) in near or x == y for i, p in enumerate(found) for r in found[:i] for x in p for y in r)


def test_records_come_back():
    plan, rng = pairs.make("t", "fake_garnet", FIVE, 1, 12, 7), np.random.default_rng(1)
    want_a, want_b, memories = [], [], []
    for cell in plan["cells"][0]:
        read = pairs.WHEN[cell[3]] == "read"
        x = rng.integers(0, 2, (12, 5 * (1 + read)))
        memories.append(["".join(map(str, v[::-1])) for v in x])
        want_b.append(1 - 2 * x[:, :5])
        if read:
            want_a.append(1 - 2 * x[:, 5:])
    raw = pairs.pack(plan, 0, memories)
    assert np.array_equal(pairs.signs(raw["b"], 5), want_b) and np.array_equal(pairs.signs(raw["a"], 5), want_a)


def run(effect, size, seed=1, shots=120, draws=1000):
    plan = pairs.make("t", "fake_garnet", FIVE, 1, shots, seed)
    return plan, pairs.analyse(plan, [pairs.draw(plan, ideal(5), 0, np.random.default_rng(seed), effect, size)], [0], draws)


def test_nothing_and_the_table():
    plan, r = run("none", 0)
    assert r["verdict"] == "nothing" and r["linked"] == list(range(5)) and r["link"][0]["witness"] == pytest.approx(0.93 * 1.866, abs=0.08)
    rows = {(i["link"], i["moment"], i["along"], i["A_away"]): i for i in r["table"]}
    assert rows[0, "all", True, 0]["zero"][0] == pytest.approx(0.965, abs=0.01) and rows[0, "all", True, 0]["equal"][0] == pytest.approx(0.932, abs=0.015)
    assert rows[1, "all", True, 0]["zero"][0] == pytest.approx(0.7325, abs=0.01) and rows[1, "all", False, 0]["equal"][0] == pytest.approx(0.5, abs=0.015)
    text = pairs.report(plan, r)
    assert "НЕ замечают" in text and "ОБРАЗЕЦ" in text and "QB2" in text


@pytest.mark.parametrize("effect,size,verdict,what", [("stand", 0.15, "signal", "one"), ("crosstalk", 0.15, "crosstalk", None), ("line", 0.2, "signal", "two"), ("early", 0.3, "signal", "one"), ("ahead", 0.25, "signal", "+1"), ("clumps", 0.3, "signal", "clumps")])
def test_artificial_effects_are_named(effect, size, verdict, what):
    _, r = run(effect, size, shots=240)
    s = r["with a link"]["strongest"][0]
    assert r["verdict"] == verdict and (what is None or what in s["what"]), s
    if effect == "early":
        assert s["moment"] == "early"


def test_no_link_no_answer():
    plan = pairs.make("t", "fake_garnet", FIVE, 1, 60, 1)
    p = ideal(5)
    p[:, 1] = p[:, 0]
    r = pairs.analyse(plan, [pairs.draw(plan, p, 0, np.random.default_rng(1))], [0], 50)
    assert r["verdict"] == "no linked pairs" and "невозможна" in pairs.report(plan, r)


def test_circuits_give_the_state():
    pytest.importorskip("iqm.qiskit_iqm")
    from qiskit.quantum_info import Statevector

    want = ideal(1, 1.0)[0]
    for link, b, d, w, a in product((0, 1), (0, 1), (0, 1), range(5), range(4)):
        c = pairs.build([[0, 1]], (link, 90 * b, 90 * d, w, pairs.ANGLES[a]), 2, measure=False)
        assert np.allclose(Statevector(c).probabilities([0, 1]).reshape(2, 2).T, want[link, b, d, a], atol=1e-9), (link, b, d, w, a)
        half = 2 if pairs.WHEN[w] in pairs.WAIT else 0
        assert c.count_ops()["r"] == 12 + half and sorted({round(float(i.operation.params[0]) / np.pi, 6) for i in c.data if i.operation.name == "r"}) == [0.25, 0.5] + [1.0] * (half > 0)
        waited = sum(i.operation.duration for i in c.data if i.operation.name == "delay" and c.find_bit(i.qubits[0]).index == 1)
        assert waited == pytest.approx(pairs.WAIT.get(pairs.WHEN[w], 0))


def test_early_means_before_the_turn():
    pytest.importorskip("iqm.qiskit_iqm")
    for w, name in enumerate(pairs.WHEN):
        c = pairs.build(FIVE, (1, 90, 90, w, 60), 20)
        ops = [(i.operation.name, c.find_bit(i.qubits[0]).index) for i in c.data]
        after = ops[max(k for k, o in enumerate(ops) if o[0] == "measure"):]
        assert {q for o, q in after if o == "r"} == ({0, 2, 4, 6, 8} if name == "early" else set())
        assert sum(o == "measure" for o, _ in ops) == c.num_clbits == (10 if name == "read" else 5)


def test_whole_way_with_iqms_own_model(tmp_path, monkeypatch):
    pytest.importorskip("iqm.qiskit_iqm")
    from iqm.qiskit_iqm import IQMFakeGarnet
    from iqm.qiskit_iqm.qiskit_to_iqm import serialize_instructions

    monkeypatch.setattr(trio, "ROOT", tmp_path)
    monkeypatch.setattr(journal, "committed", lambda: None)
    fake, kept, name, folder = IQMFakeGarnet(), {}, SimpleNamespace(name="t"), tmp_path / "t"
    edges, cost = trio.chip("fake_garnet")
    plan = pairs.make("t", "garnet", pairs.choose(edges, cost, 2), 1, 40, 3)
    folder.mkdir()
    (folder / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    journal.write(folder, "plan", ["plan.json"])

    class Machine:
        num_qubits = 20

        def run(self, batch, shots):
            from qiskit_aer import AerSimulator

            native = [list(serialize_instructions(c, qubit_index_to_name={q: f"QB{q + 1}" for q in range(20)})) for c in batch]
            assert len(native) == pairs.CIRCUITS and {i.name for c in native for i in c} == {"prx", "cz", "barrier", "measure", "delay"}
            kept["answer"] = AerSimulator(noise_model=fake.noise_model, seed_simulator=1).run(batch, shots=shots, memory=True).result()
            return SimpleNamespace(job_id=lambda: "SECRET-ID")

        def retrieve_job(self, i):
            return SimpleNamespace(status=lambda: SimpleNamespace(name="DONE"), result=lambda: kept["answer"])

    monkeypatch.setattr(trio, "backend", lambda device: Machine())
    monkeypatch.setattr("builtins.input", lambda _: "нет")
    with pytest.raises(SystemExit):
        pairs.cmd_submit(name)
    assert not kept
    monkeypatch.setattr("builtins.input", lambda _: "да")
    pairs.cmd_submit(name)
    pairs.cmd_fetch(name)
    pairs.cmd_analyse(name)
    r = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    assert r["linked"] == [0, 1] and r["verdict"] == "nothing" and journal.check(folder) == []
    out = tmp_path / "public"
    journal.export(folder, out)
    assert all(b"SECRET" not in f.read_bytes() for f in out.iterdir())
    with pytest.raises(SystemExit) as e:
        pairs.cmd_again(SimpleNamespace(name=str(out)))
    assert not e.value.code


def test_plans_are_not_mixed_up(tmp_path, monkeypatch):
    monkeypatch.setattr(trio, "ROOT", tmp_path)
    (tmp_path / "t").mkdir()
    (tmp_path / "t" / "plan.json").write_text(json.dumps(trio.make("t", "garnet", [[0, 1, 2]], 1, 10, 1)), encoding="utf-8")
    with pytest.raises(SystemExit, match="другого опыта"):
        pairs.cmd_submit(SimpleNamespace(name="t"))
