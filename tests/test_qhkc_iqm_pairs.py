"""Separate pairs born in a turned position on IQM's chip: plan, circuits, records, verdicts; the circuits run in .venv/iqm."""
import json
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from holo_quant.qhkc_ibm import journal, plan as planning
from holo_quant.qhkc_iqm import pairs, trio

FIVE, THREE = [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]], [[1, 0, 2], [4, 3, 5], [7, 6, 8], [10, 9, 11]]


def ideal(own, visible=0.93):
    """P(A, B ...) [group, link, birth, direction, angle, result]; an exchanged particle has every angle with the other sign"""
    n, size = len(own), len(own[0])
    at = lambda x: np.array([[np.cos(np.radians(x / 2)), np.sin(np.radians(x / 2))], [-np.sin(np.radians(x / 2)), np.cos(np.radians(x / 2))]])      # noqa: E731
    out = np.zeros((n, 2, 2, 2, 4, 2 ** size))
    for link, b, d, a in np.ndindex(2, 2, 2, 4):
        state = np.zeros(2 ** size)
        state[0], state[-1] = (0.75 ** 0.5, 0.5) if link else (1, 0)
        for g, o in enumerate(own):
            turn = at((1 - 2 * o[0]) * (pairs.ANGLES[a] - 90 * b))
            for i in o[1:]:
                turn = np.kron(turn, at((1 - 2 * i) * 90 * (d - b)))
            out[g, link, b, d, a] = visible * (turn @ state) ** 2 + (1 - visible) / 2 ** size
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
    raw = pairs.pack(plan, plan["cells"][0], memories)
    assert pairs.parts(plan) == ["0a", "0b", "0c"] and sum((pairs.cells_of(plan, p) for p in pairs.parts(plan)), []) == plan["cells"][0]
    assert np.array_equal(pairs.signs(raw["b"], 5), want_b) and np.array_equal(pairs.signs(raw["a"], 5), want_a)


def run(effect, size, seed=1, shots=120, draws=1000, groups=FIVE):
    plan = pairs.make("t", "fake_garnet", groups, 1, shots, seed)
    return plan, pairs.analyse(plan, [pairs.draw(plan, ideal(plan["own"]), 0, np.random.default_rng(seed), effect, size)], [0], draws)


def test_nothing_and_the_table():
    plan, r = run("none", 0)
    assert r["verdict"] == "nothing" and r["linked"] == list(range(5)) and r["link"][0]["witness"] == pytest.approx(0.93 * 1.866, abs=0.08)
    rows = {(i["link"], i["moment"], i["along"], i["A_away"]): i for i in r["table"]}
    assert rows[0, "all", True, 0]["zero"][0] == pytest.approx(0.965, abs=0.01) and rows[0, "all", True, 0]["equal"][0] == pytest.approx(0.932, abs=0.015)
    assert rows[1, "all", True, 0]["zero"][0] == pytest.approx(0.7325, abs=0.01) and rows[1, "all", False, 0]["equal"][0] == pytest.approx(0.5, abs=0.015)
    text = pairs.report(plan, r)
    assert "НЕ замечают" in text and "ОБРАЗЕЦ" in text and "QB2" in text


@pytest.mark.parametrize("effect,size,verdict,what", [("stand", 0.15, "signal", "one"), ("crosstalk", 0.15, "crosstalk", None), ("line", 0.08, "signal", "two"), ("early", 0.3, "signal", "one"), ("ahead", 0.25, "signal", "+1"), ("clumps", 0.3, "signal", "clumps")])
def test_artificial_effects_are_named(effect, size, verdict, what):
    _, r = run(effect, size, shots=240)
    s = r["with a link"]["strongest"][0]
    assert r["verdict"] == verdict and (what is None or what in s["what"]), s
    if effect == "early":
        assert s["moment"] == "early"


def test_triples():
    plan, r = run("none", 0, groups=THREE)
    rows = {(i["link"], i["moment"], i["along"], i["A_away"]): i for i in r["table"]}
    assert r["verdict"] == "nothing" and r["linked"] == [0, 1, 2, 3] and r["link"][0]["witness"] == pytest.approx(0.93 * 1.866 - 0.07 / 2, abs=0.08)
    assert rows[1, "all", True, 0]["zero"][0] == pytest.approx(0.7325, abs=0.015) and rows[1, "all", True, 90]["equal"][0] == pytest.approx(0.965, abs=0.01) and rows[1, "all", False, 0]["equal"][0] == pytest.approx(0.5, abs=0.015)
    assert "троек" in pairs.report(plan, r) and "Б QB3" in pairs.report(plan, r)
    for i in r["arrows"]:
        assert all(abs(i[k]["angle"] - i["born"]) < 4 * i[k]["se"] and 0.3 < i[k]["length"] < 0.65 for k in ("at birth", "A at home", "A away")), i
    assert "длина" in pairs.report(plan, r)
    for effect, size, verdict, what in (("stand", 0.12, "signal", "one"), ("line", 0.12, "signal", "two"), ("crosstalk", 0.12, "crosstalk", "")):
        _, r = run(effect, size, shots=240, groups=THREE)
        assert r["verdict"] == verdict and what in r["with a link"]["strongest"][0]["what"], r["with a link"]


def test_every_particle_of_a_triple_has_its_own_birth():
    seen = {tuple(o) for k in range(40) for o in pairs.make("t", "x", THREE, 1, 10, k)["own"]}
    assert seen == set(product((0, 1), repeat=3)) - {(0, 0, 0), (1, 1, 1)} and pairs.make("t", "x", FIVE, 1, 10, 1)["own"] == [[0, 0]] * 5


def test_a_return_to_the_own_position_is_found():
    """B stands up in its own position of birth only when A is turned to its own"""
    plan = pairs.make("t", "x", THREE, 1, 240, 3)
    raw, rng, cells = pairs.draw(plan, ideal(plan["own"]), 0, np.random.default_rng(3)), np.random.default_rng(4), np.array(plan["cells"][0])
    y = np.unpackbits(raw["b"], axis=-1)
    use = (cells[:, 0] == 1) & (cells[:, 3] > 0) & (cells[:, 1] == cells[:, 2]) & (cells[:, 4] == cells[:, 1])
    y[use] = np.where(rng.random(y[use].shape) < 0.15, 0, y[use])
    r = pairs.analyse(plan, [{**raw, "b": np.packbits(y, axis=-1)}], [0], 1000)
    assert r["verdict"] == "signal" and any("home" in i["what"] for i in r["with a link"]["strongest"])
    assert np.mean([i["A at home"]["length"] - i["A away"]["length"] for i in r["arrows"]]) > 0.04


def test_response_of_every_b():
    plan = pairs.make("t", "x", FIVE, 1, 240, 3)
    for effect, linked, unlinked in (("none", 0, 0), ("stand", 0.2, 0), ("crosstalk", 0.2, 0.2)):
        raw = pairs.draw(plan, ideal(plan["own"]), 0, np.random.default_rng(5), effect, 0.2)
        for row in pairs.slopes(plan, [raw], [0]):
            for key, want in (("link, after", linked), ("no link, after", unlinked)):
                assert abs(row[key][0] - want) < 4.5 * row[key][1] and row[key][1] < 0.05, (effect, row)


def test_a_triple_counts_only_if_all_three_are_linked():
    """Mixtures in which one particle is separate: never above 1, whichever particle it is"""
    x = np.array([[0, 1], [1, 0]])
    xxx, rng = np.kron(np.kron(x, x), x), np.random.default_rng(1)
    worst = 0
    for _ in range(4000):
        pair, one = rng.normal(size=4), rng.normal(size=2)
        state = np.kron(pair / np.linalg.norm(pair), one / np.linalg.norm(one)).reshape(2, 2, 2).transpose(rng.permutation(3)).ravel()
        worst = max(worst, 2 * (state[0] ** 2 + state[7] ** 2) - 1 + abs(state @ xxx @ state))
    assert 0.9 < worst <= 1 + 1e-9


def test_no_link_no_answer():
    plan = pairs.make("t", "fake_garnet", FIVE, 1, 60, 1)
    p = ideal(plan["own"])
    p[:, 1] = p[:, 0]
    r = pairs.analyse(plan, [pairs.draw(plan, p, 0, np.random.default_rng(1))], [0], 50)
    assert r["verdict"] == "no linked pairs" and "невозможна" in pairs.report(plan, r)


def test_circuits_give_the_state():
    pytest.importorskip("iqm.qiskit_iqm")
    from qiskit.quantum_info import Statevector

    for group, own in (([0, 1], [0, 0]), ([1, 0, 2], [0, 0, 0]), ([1, 0, 2], [0, 1, 0]), ([1, 0, 2], [1, 0, 1]), ([1, 0, 2], [1, 1, 0])):
        want = ideal([own], 1.0)[0]
        for link, b, d, w, a in product((0, 1), (0, 1), (0, 1), range(5), range(4)):
            c = pairs.build([group], (link, 90 * b, 90 * d, w, pairs.ANGLES[a]), 3, measure=False, own=[own])
            assert np.allclose(Statevector(c).probabilities(group[::-1]), want[link, b, d, a], atol=1e-9), (group, link, b, d, w, a)
    for w in range(5):
        c = pairs.build([[0, 1]], (1, 90, 0, w, 30), 2, measure=False)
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
    fake, kept, name, folder = IQMFakeGarnet(), [], SimpleNamespace(name="t"), tmp_path / "t"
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
            assert len(native) <= 100 and {i.name for c in native for i in c} == {"prx", "cz", "barrier", "measure", "delay"}
            if len(kept) == 1 and "refused" not in kept:
                kept.append("refused")
                return SimpleNamespace(job_id=lambda: "1-SECRET-ID")
            kept.append(AerSimulator(noise_model=fake.noise_model, seed_simulator=1).run(batch, shots=shots, memory=True).result())
            return SimpleNamespace(job_id=lambda: f"{len(kept) - 1}-SECRET-ID")

        def retrieve_job(self, i):
            answer = kept[int(i.split("-")[0])]
            return SimpleNamespace(status=lambda: SimpleNamespace(name="ERROR" if answer == "refused" else "DONE"), result=lambda: answer)

    monkeypatch.setattr(trio, "backend", lambda device: Machine())
    monkeypatch.setattr("builtins.input", lambda _: "нет")
    with pytest.raises(SystemExit):
        pairs.cmd_submit(name)
    assert not kept
    monkeypatch.setattr("builtins.input", lambda _: "да")
    for _ in range(3):
        pairs.cmd_submit(name)
    with pytest.raises(SystemExit, match="Уже"):
        pairs.cmd_submit(name)
    pairs.cmd_fetch(name)
    with pytest.raises(SystemExit, match="один раз"):
        pairs.cmd_analyse(name)
    pairs.cmd_submit(name)                                                                     # the second part was refused by the machine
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
