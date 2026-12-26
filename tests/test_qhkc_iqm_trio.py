"""One A linked with two B on IQM's chip: plan, circuits, records; the circuits run in .venv/iqm."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from holo_quant.qhkc_ibm import journal, plan as planning, trio
from holo_quant.qhkc_iqm import moments, trio as iqm

PATHS = [[0, 1, 2], [3, 4, 5]]


def ideal(triples, visible=0.95):
    """P(A, B1, B2) [triple, kind, direction of B, turn of A, A, B1, B2]"""
    at = lambda x: np.array([[np.cos(np.radians(x / 2)), np.sin(np.radians(x / 2))], [-np.sin(np.radians(x / 2)), np.cos(np.radians(x / 2))]])      # noqa: E731
    out = np.zeros((triples, 4, 2, 2, 2, 2, 2))
    for kind, d, t in np.ndindex(4, 2, 2):
        state = np.zeros((2, 2, 2))
        state[0, 0, 0], state[1, 1, 1] = {0: (1, 0), 1: (0.5 ** 0.5, 0.5 ** 0.5), 2: (0.8 ** 0.5, 0.2 ** 0.5), 3: (1, 0)}[kind]
        p = np.einsum("abc,xa,yb,zc->xyz", state, at(iqm.TURN[kind] * t), at(90 * d), at(90 * d)) ** 2
        out[:, kind, d, t] = visible * p + (1 - visible) / 8
    return out


def small(shots=60, jobs=1, seed=5394):
    return iqm.make("t", "fake_garnet", PATHS, jobs, shots, seed)


def test_plan_is_balanced_and_sealed():
    p = small()
    assert p["sha256"] == planning.digest(json.loads(json.dumps(p))) and p == small() and iqm.SLOTS == 48
    cells = np.array(p["cells"][0])
    assert all((cells[:, g] == k).all(1).sum() == n for g in (0, 1) for k, n in iqm.CELLS.items()) and sorted(p["order"][0]) == list(range(96))


def test_chains_do_not_touch():
    edges = [(q, q + 1) for q in range(19) if q % 5 != 4] + [(q, q + 5) for q in range(15)]
    paths = iqm.choose(edges, {q: 0.05 for q in range(20)}, 20)
    near = {frozenset(e) for e in edges}
    assert len(paths) >= 3 and all(frozenset((a, b)) in near and frozenset((a, c)) in near for b, a, c in paths)
    assert not any(frozenset((x, y)) in near or x == y for i, p in enumerate(paths) for r in paths[:i] for x in p for y in r)


def test_records_come_back_in_the_order_of_the_plan():
    plan, rng = small(), np.random.default_rng(1)
    memories, want = [], {"not read": np.zeros((48, 2, 4), int), "read": np.zeros((48, 2, 8), int)}
    for k in plan["order"][0]:
        read = k % 2
        x = rng.integers(0, 2, (60, 2, 2 + read))
        memories.append(["".join(map(str, s.ravel()[::-1])) for s in x])
        v = 2 * x[..., 0] + x[..., 1] + (4 * x[..., 2] if read else 0)
        want[trio.QUESTIONS[read]][k // 2] = [np.bincount(v[:, g], minlength=4 + 4 * read) for g in (0, 1)]
    got = iqm.reduce(plan, 0, iqm.pack(plan, 0, memories))
    assert all(np.array_equal(got[q], want[q]) for q in trio.QUESTIONS)


def test_artificial_runs_have_the_wanted_shares():
    plan = small(400)
    d, cells = iqm.reduce(plan, 0, moments.draw(plan, ideal(2), 0, np.random.default_rng(1))), np.array(plan["cells"][0])
    for cell in iqm.CELLS:
        n = d["read"][(cells[:, 0] == cell).all(1), 0].sum(0)
        assert np.allclose(n / n.sum(), ideal(1)[0][cell].ravel(), atol=0.05), cell


def run(test, size, seed=1, shots=1500, draws=800):
    plan = iqm.make("t", "fake_garnet", [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]], 1, shots, seed)
    return iqm.analyse(plan, [moments.draw(plan, ideal(4), 0, np.random.default_rng(seed), test, size)], [0], draws)


def test_verdicts():
    r = run("none", 0.0)
    assert r["verdict"] == r["verdict_moments"] == "nothing" and len(r["linked"]) == 4 and r["runs_per_triple"] == 96 * 1500 and "QB2" in iqm.report(small(), {**r, "linked": [0, 1], "link": r["link"][:2]})
    assert run("turn", 0.05)["verdict"] == "turn" and run("read", 0.05)["verdict"] == "read" and run("crosstalk", 0.06)["verdict"] == "crosstalk"


def test_a_correlation_of_unknown_kind_is_found():
    for test, size, place in (("clumps", 0.1, "neighbours"), ("together", 0.4, "between triples"), ("earlier", 0.04, "shift"), ("number", 0.03, "number")):
        r = run(test, size)
        assert r["verdict_moments"] == "unexplained" and r["moments"]["with a link"][place]["p"] < 0.01, test
        if test in ("clumps", "together"):
            assert r["verdict"] == "nothing"                                                   # the share of 50 % does not show it
        if test == "earlier":
            assert r["moments"]["with a link"]["shift"]["circuits"] == 1


def test_circuits_give_the_state():
    pytest.importorskip("iqm.qiskit_iqm")
    from qiskit.quantum_info import Statevector

    want = ideal(1, 1.0)[0]
    for cell in np.ndindex(4, 2, 2):
        c = iqm.build([[0, 1, 2]], [cell], True, 3, measure=False)
        assert set(c.count_ops()) == {"r", "cz", "barrier"} and c.count_ops()["r"] == 12
        p = Statevector(c).probabilities([1, 0, 2]).reshape(2, 2, 2).transpose(2, 1, 0)
        assert np.allclose(p, want[cell], atol=1e-9), cell
        assert {round(float(i.operation.params[0]), 9) for i in c.data if i.operation.name == "r"} == {round(np.pi / 4, 9), round(np.pi / 2, 9)}      # the same strengths in every cell


def test_the_result_of_a_is_tilted_and_known_physics_balances_it():
    p = ideal(1, 1.0)[0, 2, 1, 1]                                                              # tilted, B at 90 degrees, A turned by 45
    a, equal = p.sum((1, 2)), p[:, 0, 0] + p[:, 1, 1]
    assert a[0] == pytest.approx(0.712, abs=0.001) and equal[0] / a[0] == pytest.approx(0.699, abs=0.001) and equal[1] / a[1] == pytest.approx(0.009, abs=0.001) and equal.sum() == pytest.approx(0.5)


def test_whole_way_with_iqms_own_model(tmp_path, monkeypatch):
    pytest.importorskip("iqm.qiskit_iqm")
    from iqm.qiskit_iqm import IQMFakeGarnet
    from iqm.qiskit_iqm.qiskit_to_iqm import serialize_instructions

    monkeypatch.setattr(iqm, "ROOT", tmp_path)
    monkeypatch.setattr(journal, "committed", lambda: None)
    machine, shots, kept = IQMFakeGarnet(), 40, {}
    chains = iqm.choose(sorted({tuple(sorted(e)) for e in machine.coupling_map.get_edges()}), {q: 0.05 for q in range(20)}, 1)
    plan = iqm.make("t", "garnet", chains, 1, shots, 3)
    (tmp_path / "t").mkdir()
    (tmp_path / "t" / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    journal.write(tmp_path / "t", "plan", ["plan.json"])

    class Machine:
        num_qubits = 20

        def run(self, batch, shots):
            from qiskit_aer import AerSimulator

            native = [list(serialize_instructions(c, qubit_index_to_name={q: f"QB{q + 1}" for q in range(20)})) for c in batch]
            assert len(native) == 96 and {i.name for c in native for i in c} == {"prx", "cz", "barrier", "measure"}
            kept["answer"] = AerSimulator(noise_model=machine.noise_model, seed_simulator=1).run(batch, shots=shots, memory=True).result()
            return SimpleNamespace(job_id=lambda: "SECRET-ID")

        def retrieve_job(self, i):
            assert i == "SECRET-ID"
            return SimpleNamespace(status=lambda: SimpleNamespace(name="DONE"), result=lambda: kept["answer"])

    monkeypatch.setattr(iqm, "backend", lambda device: Machine())
    monkeypatch.setattr("builtins.input", lambda _: "нет")
    name = SimpleNamespace(name="t")
    with pytest.raises(SystemExit):
        iqm.cmd_submit(name)
    assert not kept
    monkeypatch.setattr("builtins.input", lambda _: "да")
    iqm.cmd_submit(name)
    with pytest.raises(SystemExit, match="Уже"):
        iqm.cmd_submit(name)
    iqm.cmd_fetch(name)
    d = [iqm.reduce(plan, 0, iqm.records(tmp_path / "t", plan, [0])[0])]
    cells, p = np.array(plan["cells"][0])[:, 0], d[0]["read"][:, 0]
    sorted_equal = p[(cells == (1, 1, 1)).all(1)].sum(0)
    assert (sorted_equal[0] + sorted_equal[3]) / sorted_equal[:4].sum() > 0.8 and (sorted_equal[4] + sorted_equal[7]) / sorted_equal[4:].sum() < 0.2
    assert [x["event"] for x in journal.lines(tmp_path / "t")] == ["plan", "sending", "sent", "received"] and journal.check(tmp_path / "t") == []
    out = tmp_path / "public"
    names = journal.export(tmp_path / "t", out)
    assert "jobs.json" not in names and all(b"SECRET" not in f.read_bytes() for f in out.iterdir())


def test_the_number_of_jobs_is_settled_before_the_result(tmp_path, monkeypatch):
    monkeypatch.setattr(iqm, "ROOT", tmp_path)
    plan, name, folder = iqm.make("t", "garnet", PATHS, 3, 200, 3), SimpleNamespace(name="t"), tmp_path / "t"
    folder.mkdir()
    (folder / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    rng = np.random.default_rng(1)
    for j in (0, 1):
        np.savez_compressed(folder / f"raw_{j}.npz", **{k: rng.integers(0, 256, (48, 200, 1), np.uint8) for k in ("not_read", "read")})
    (folder / "jobs.json").write_text(json.dumps({"0": {"id": "x", "done": True}, "1": {"id": "y", "done": True}}))
    with pytest.raises(SystemExit, match="один раз"):
        iqm.cmd_analyse(name)
    iqm.cmd_close(name)
    with pytest.raises(SystemExit, match="закрыта"):
        iqm.cmd_submit(name)
    iqm.cmd_analyse(name)
    assert json.loads((folder / "result.json").read_text())["runs_per_triple"] == 2 * 96 * 200
    with pytest.raises(SystemExit, match="нечего"):
        iqm.cmd_close(name)


def test_token_is_never_shown(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(iqm, "TOKEN", tmp_path / "a" / "resonance_token")
    monkeypatch.delenv("IQM_TOKEN", raising=False)
    monkeypatch.setattr(iqm.getpass, "getpass", lambda _: " SECRET ")
    monkeypatch.setattr(iqm, "cmd_device", lambda a: None)
    iqm.cmd_login(SimpleNamespace(device="garnet"))
    assert (tmp_path / "a" / "resonance_token").read_text(encoding="utf-8") == "SECRET" and "SECRET" not in capsys.readouterr().out
