"""One A linked with two B on a processor of IQM (Garnet): the sixth experiment on a machine of another manufacturer. The owner's idea.

    python -m holo_quant.qhkc_iqm.trio login | device | plan NAME [--shots N --jobs J] | simulate NAME [--test turn] | submit NAME | fetch NAME | close NAME | analyse NAME | again FOLDER

Two kinds of triples, mixed at random:

* equal: (|000> + |111>) / sqrt 2, A is turned by 0 or 90 degrees. Whatever the angle, A gives 0 and 1 equally often.
* tilted: sqrt 0.8 |000> + sqrt 0.2 |111>, A is turned by 0 or 45 degrees. After the turn A gives 0 in 71 % of cases, so its result is almost set by us. Known physics balances this exactly:
  B1 = B2 in 70 % if A gave 0, in 1 % if it gave 1, and in 50 % together. The owner's question is whether the balance is exact.

For both kinds there are triples without a link that get the same pulses. The reference by reshuffling and the statistics are those of ``qhkc_ibm.trio``. Rules, fixed before the main run: a triple
counts if the equal kind proves a common link of all three (as there). Four questions: does the turn of A change the share of B1 = B2, for each kind of link, A not read and read. p is multiplied by
4; a signal is p < 0.01. It is crosstalk if the triples without a link give a signal as well (also with p multiplied by 4).

Besides this ``moments`` looks for a correlation of B1 and B2 of any kind at the moment of the turn: clumps, shifts in time, the number of A turned at once. Its rules are written there.

What differs from the version for IBM:

* A stands next to both B (B1 - A - B2), because the chip has 20 qubits.
* Every repetition is a run of its own; the qubits calm down by themselves between the runs.
* Every slot is two circuits with the same settings, one without a reading of A and one in which A is read at the same moment as B1 and B2. All circuits of a job go in random order.
* A turn by any angle is two equal pulses of 45 degrees; the angle is set by their phases only.

If the credits run out before all jobs of a plan are sent, ``close`` ends the sending for good. It is possible only before the result is computed, so the number of jobs cannot depend on the result.

The token is stored in the user's folder by ``login`` and is never printed, sent anywhere except to IQM, or kept in the project.
"""
from __future__ import annotations

import argparse
import getpass
import gzip
import json
import math
import os
import secrets
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

from ..qhkc_ibm import journal, plan as planning, trio
from . import moments

URL, ROOT = "https://resonance.iqm.tech/", journal.CODE.parents[2] / "datasets" / "results" / "iqm"
TOKEN = Path.home() / ".iqm" / "resonance_token"
# kind of a triple: 0 = equal without a link, 1 = equal, 2 = tilted, 3 = tilted without a link; the cell is (kind, direction of B: 0 = z, 1 = 90 degrees, A turned or not)
SOURCE, TURN = (0.0, 90.0, math.degrees(2 * math.asin(math.sqrt(0.2))), 0.0), (90.0, 90.0, 45.0, 45.0)
CELLS = {(1, 1, 0): 7, (1, 1, 1): 7, (2, 1, 0): 8, (2, 1, 1): 8, (1, 0, 0): 4, (0, 1, 0): 3, (0, 1, 1): 3, (3, 1, 0): 4, (3, 1, 1): 4}
LINKED, CONTROL = {"equal": 1, "tilted": 2}, {"equal": 0, "tilted": 3}
SLOTS = sum(CELLS.values())
CREDITS_PER_SECOND, SECONDS_PER_RUN = 0.5, 4.3e-4                                              # Garnet: price list of IQM; measured in the trial, 1920 runs in 0.82 s


# ====================================================================== plan
def choose(edges, cost: dict, wanted: int) -> list[list[int]]:
    """As many chains B1 - A - B2 as possible, not touching one another; of these the ones with the smallest errors"""
    near: dict = {}
    for a, b in edges:
        near.setdefault(a, set()).add(b)
        near.setdefault(b, set()).add(a)
    chains = [(b, a, c) for a in near for b, c in combinations(sorted(near[a]), 2)]
    price = {p: sum(cost.get(q, 1.0) for q in p) for p in chains}
    best: tuple = (0, 0.0, [])

    def go(taken: list, free: list, total: float) -> None:
        nonlocal best
        if (len(taken), -total) > (best[0], -best[1]):
            best = (len(taken), total, taken)
        if len(taken) == wanted:
            return
        for i, p in enumerate(free):
            around = set(p) | {y for q in p for y in near[q]}
            go(taken + [p], [r for r in free[i + 1:] if not around & set(r)], total + price[p])

    go([], sorted(chains, key=price.get), 0.0)
    return [list(map(int, p)) for p in best[2]]


def make(name: str, device: str, paths, jobs: int, shots: int, seed: int) -> dict:
    """cells[job][slot][triple] = [kind, direction of B, turn of A]; order[job] = circuits, 2 slot + (1 if A is read)"""
    rng, cells = np.random.default_rng(seed), np.repeat(np.array(list(CELLS)), list(CELLS.values()), axis=0)
    body = {"name": name, "device": device, "kind_of_plan": "trio on IQM, equal and tilted", "paths": [list(map(int, p)) for p in paths], "jobs": jobs, "shots": shots, "seed": seed,
            "cells": [np.stack([cells[rng.permutation(SLOTS)] for _ in paths], 1).tolist() for _ in range(jobs)], "order": [rng.permutation(2 * SLOTS).tolist() for _ in range(jobs)]}
    return {**body, "sha256": planning.digest(body)}


# ====================================================================== circuits in the native gates r and cz
def pulses(degrees: float) -> tuple[float, float]:
    """Phases of two pulses of 45 degrees that together take |0> to cos(x / 2) |0> + sin(x / 2) |1>, 0 <= x <= 90 degrees"""
    def state(first, second):
        v = np.array([1, 0], complex)
        for phase in (first, second):
            v = np.array([[math.cos(math.pi / 8), -1j * np.exp(-1j * phase) * math.sin(math.pi / 8)], [-1j * np.exp(1j * phase) * math.sin(math.pi / 8), math.cos(math.pi / 8)]]) @ v
        return v

    low, high = 0.0, math.pi                                                                  # difference of the phases: 0 turns by 90 degrees, pi by nothing
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if 2 * math.degrees(math.asin(min(1.0, abs(state(0.0, middle)[1])))) > degrees else (low, middle)
    if degrees == 0:
        return math.pi / 2, 3 * math.pi / 2
    v = state(0.0, low)
    shift = float(np.angle(v[0]) - np.angle(v[1]))
    return shift, shift + low


def build(paths, cells, read: bool, qubits: int, measure: bool = True):
    """One circuit: ``cells`` of all triples. Bits: B1, B2 (and A) of the first triple, then of the next."""
    from qiskit import QuantumCircuit

    c, used, each = QuantumCircuit(qubits, len(paths) * (2 + read)), [q for p in paths for q in p], 2 + read

    def y(angle, q):
        c.r(abs(angle), math.copysign(math.pi / 2, angle), q)

    def prepare(q, degrees):
        for phase in pulses(degrees):
            c.r(math.pi / 4, phase, q)

    def turn(q, degrees):
        """Brings the axis at this angle to z: the way back of ``prepare``"""
        for phase in reversed(pulses(degrees)):
            c.r(math.pi / 4, phase + math.pi, q)

    for p, (kind, _, _) in zip(paths, cells):
        prepare(p[1], SOURCE[kind])
    c.barrier(used)
    for end in (0, 2):
        for p in paths:
            y(-math.pi / 2, p[end])
        c.barrier(used)
        for p in paths:
            c.cz(p[1], p[end])
        c.barrier(used)
        for p in paths:
            y(math.pi / 2, p[end])
        c.barrier(used)
    for p, (kind, _, t) in zip(paths, cells):                                                  # the triple is linked; now the action on A
        turn(p[1], TURN[kind] * t)
    c.barrier(used)
    for p, (_, d, _) in zip(paths, cells):
        turn(p[0], 90.0 * d)
        turn(p[2], 90.0 * d)
    c.barrier(used)
    if measure:
        for g, p in enumerate(paths):
            for i, q in enumerate((p[0], p[2], p[1])[:each]):
                c.measure(q, each * g + i)
    return c


def circuits(plan: dict, job: int, qubits: int) -> list:
    return [build(plan["paths"], plan["cells"][job][k // 2], bool(k % 2), qubits) for k in plan["order"][job]]


# ====================================================================== records
def bits(memory: list[str], n: int) -> np.ndarray:
    """Qiskit writes bit 0 last -> [shot, bit]"""
    return np.array([[ch == "1" for ch in m.replace(" ", "")[::-1]] for m in memory], np.uint8).reshape(len(memory), n)


def reduce(plan: dict, job: int, raw: dict) -> dict:
    """Packed bits [circuit, shot, byte] in the order of execution -> counts as in ``qhkc_ibm.trio``"""
    n, shots = len(plan["paths"]), plan["shots"]
    out = {"not read": np.zeros((SLOTS, n, 4), int), "read": np.zeros((SLOTS, n, 8), int)}
    for read, name in enumerate(trio.QUESTIONS):
        x = np.unpackbits(raw[name.replace(" ", "_")], axis=-1, count=n * (2 + read)).reshape(SLOTS, shots, n, 2 + read)
        v = 2 * x[..., 0] + x[..., 1] + (4 * x[..., 2] if read else 0)
        slots = [k // 2 for k in plan["order"][job] if k % 2 == read]
        out[name][slots] = np.stack([(v == i).sum(1) for i in range(4 + 4 * read)], -1)
    return out


def pack(plan: dict, job: int, memories: list[list[str]]) -> dict:
    n, out = len(plan["paths"]), {"not_read": [], "read": []}
    for k, m in zip(plan["order"][job], memories):
        out["read" if k % 2 else "not_read"].append(np.packbits(bits(m, n * (2 + k % 2)), axis=-1))
    return {k: np.array(v) for k, v in out.items()}


# ====================================================================== analysis
def analyse(plan: dict, raws: list[dict], jobs: list[int], draws: int = 5000) -> dict:
    if planning.digest(plan) != plan["sha256"]:
        raise ValueError("the plan was changed after it had been made")
    data = [reduce(plan, j, raw) for j, raw in zip(jobs, raws)]
    w = trio.linked(plan, data, jobs)
    good = [g for g, x in enumerate(w) if x["witness"] - 3 * x["se"] > 1.5]
    out = {"link": w, "linked": good, "runs_per_triple": int(sum(d[q][:, 0].sum() for d in data for q in trio.QUESTIONS))}
    if len(good) < 2:
        return {**out, "verdict": "no linked triples"}
    out["table"] = trio.table(plan, data, jobs, good, CELLS)
    for key, kinds in (("with a link", LINKED), ("without a link", CONTROL)):
        out[key] = {name: trio.test(plan, data, jobs, good, kind, draws, kind) for name, kind in kinds.items()}
        for r in out[key].values():
            for q in trio.QUESTIONS:
                r[q]["p"] = min(1.0, 2 * r[q]["p"])                                          # there for two questions, here for four
    heard, control = ({q for r in out[key].values() for q in trio.QUESTIONS if r[q]["p"] < trio.ALPHA} for key in ("with a link", "without a link"))
    out["verdict"] = "nothing" if not heard else "crosstalk" if control else "turn" if "not read" in heard else "read"
    m = out["moments"] = {key: moments.test(plan, raws, jobs, good, tuple(kinds.values()), max(1000, draws * 2 // 5), kinds["equal"]) for key, kinds in (("with a link", LINKED), ("without a link", CONTROL))}
    heard, control = ({k for k, v in m[key].items() if v["p"] < trio.ALPHA} for key in ("with a link", "without a link"))
    out["verdict_moments"] = "nothing" if not heard else "crosstalk" if control else "unexplained"
    return out


MOMENTS = {"nothing": "Корреляции Б1 и Б2 другого вида (слипания, сдвига, накопления) НЕ видно.",
           "crosstalk": "Слипание, сдвиг или накопление есть, но и у троек без связи: это память или помеха чипа.",
           "unexplained": "В момент поворота А видна корреляция Б1 и Б2 (слипание, сдвиг или накопление), без связи её нет. НЕОБЪЯСНЁННЫЙ СИГНАЛ, ещё не открытие: повторить на другой машине."}


def report(plan: dict, r: dict) -> str:
    L = [f"Опыт {plan['name']} на {plan['device']}: запусков {r['runs_per_triple']}.", "", trio.TEXT[r["verdict"]], *([MOMENTS[r["verdict_moments"]]] if "moments" in r else []), "", f"Общая связь всех трёх частиц подтверждена у {len(r['linked'])} троек из {len(plan['paths'])} (число больше 1,5):"]
    L += [f"  Б1 QB{p[0] + 1} – А QB{p[1] + 1} – Б2 QB{p[2] + 1}: {w['witness']:.3f} ± {w['se']:.3f}" + ("" if g in r["linked"] else "   НЕ зачтена") for g, (p, w) in enumerate(zip(plan["paths"], r["link"]))]
    if "table" in r:
        rows = {(i["linked"], i["turn_A"]): i for i in r["table"] if i["direction_B"] == 90}
        L += ["", "Как часто Б1 = Б2 при чтении под 90°, %:", f"  {'':<34}{'А не читали':<18}{'А прочитали':<18}{'А дала 0 в':<13}{'если А = 0':<13}если А = 1"]
        for kind, name in ((1, "равная связь"), (2, "перекошенная 80/20"), (0, "без связи"), (3, "без связи")):
            for t in (0, 90):
                i = rows[kind, t]
                n = np.array(i["read"]["counts"]).reshape(2, 4).sum(1)
                sort = [f"{100 * v:.2f}" if v is not None else "—" for v in i["equal_if_A"]]
                L.append(f"  {name + f', А на {TURN[kind] if t else 0:.0f}°':<34}" + "".join(f"{100 * i[q]['equal'][0]:.2f} ± {100 * i[q]['equal'][1]:.2f}".ljust(18) for q in trio.QUESTIONS) + f"{100 * n[0] / n.sum():<13.1f}{sort[0]:<13}{sort[1]}")
        L += ["", f"Меняет ли поворот А долю Б1 = Б2 (порог p < {trio.ALPHA}):"]
        for key, end in (("with a link", ""), ("without a link", ", без связи (контроль)")):
            for name, label in (("equal", "равная, 90°"), ("tilted", "перекошенная, 45°")):
                L += [f"  {label}{end}, А {'не читали' if q == 'not read' else 'прочитали'}: {100 * r[key][name][q]['effect'][0]:+.2f} ± {100 * r[key][name][q]['effect'][1]:.2f} %, p = {r[key][name][q]['p']:.3g}" for q in trio.QUESTIONS]
    if "moments" in r:
        L += moments.report(r["moments"])
    return "\n".join(L)


# ====================================================================== simulation
def exact(plan: dict) -> np.ndarray:
    """P(A, B1, B2) [triple, kind, direction, turn, A, B1, B2] with the errors of IQM's own model of Garnet"""
    from iqm.qiskit_iqm import IQMFakeGarnet
    from qiskit_aer import AerSimulator

    fake = IQMFakeGarnet()
    noise, all_circuits = fake.noise_model, []
    errors = {e["gate_qubits"][0][0]: np.array(e["probabilities"]) for e in noise.to_dict()["errors"] if e["type"] == "roerror"}
    for p in plan["paths"]:
        for cell in np.ndindex(4, 2, 2):
            c = build([p], [cell], True, max(p) + 1, measure=False)
            c.save_probabilities([p[1], p[0], p[2]], label="p")
            all_circuits.append(c)
    r = AerSimulator(method="density_matrix", noise_model=noise).run(all_circuits, shots=1).result()
    if not r.success:
        raise SystemExit(r.status)
    v = np.array([r.data(k)["p"].reshape(2, 2, 2).transpose(2, 1, 0) for k in range(len(all_circuits))]).reshape(len(plan["paths"]), 4, 2, 2, 2, 2, 2)
    return np.stack([np.einsum("...xyz,xu,yv,zw->...uvw", x, *(errors.get(q, np.eye(2)) for q in (p[1], p[0], p[2]))) for x, p in zip(v, plan["paths"])])


# ====================================================================== the machine
def backend(device: str):
    from iqm.qiskit_iqm import IQMProvider

    if os.environ.get("IQM_TOKEN"):
        return IQMProvider(URL, quantum_computer=device).get_backend(use_metrics=True)
    if not TOKEN.exists():
        raise SystemExit("Сначала сохраните ключ: команда login.")
    return IQMProvider(URL, quantum_computer=device, token=TOKEN.read_text(encoding="utf-8").strip()).get_backend(use_metrics=True)


def errors_of(machine) -> dict:
    """Reading error of a qubit plus its mean cz error; 1 if the machine does not tell"""
    target, out = machine.target, {}

    def error(name, qubits):
        value = target[name].get(qubits) if name in target.operation_names else None
        return 1.0 if value is None or value.error is None else float(value.error)

    pairs = list(target["cz"])
    for q in {q for p in pairs for q in p}:
        out[q] = error("measure", (q,)) + float(np.mean([error("cz", p) for p in pairs if q in p]))
    return out


def edges_of(machine) -> list:
    return sorted({tuple(sorted(p)) for p in machine.target["cz"]})


def chip(device: str) -> tuple[list, dict]:
    if device == "fake_garnet":
        from iqm.qiskit_iqm import IQMFakeGarnet

        return sorted({tuple(sorted(e)) for e in IQMFakeGarnet().coupling_map.get_edges()}), {q: 0.05 for q in range(20)}
    m = backend(device)
    return edges_of(m), errors_of(m)


def calibration(machine, file: Path) -> dict:
    """State of the chip: quality metrics of the calibration in use"""
    try:
        body = json.loads(machine.client.get_quality_metric_set(machine._calibration_set_id).model_dump_json())
        file.write_bytes(gzip.compress(json.dumps(body, sort_keys=True).encode(), mtime=0))
        return {"calibration": str(machine._calibration_set_id)}
    except Exception as e:                                                                     # noqa: BLE001
        return {"calibration": None, "not recorded": type(e).__name__}


# ====================================================================== commands
def files(name: str):
    folder = ROOT / name
    if not (folder / "plan.json").exists():
        raise SystemExit("Опыта с таким именем нет.")
    plan, f = json.loads((folder / "plan.json").read_text(encoding="utf-8")), folder / "jobs.json"
    if planning.digest(plan) != plan["sha256"]:
        raise SystemExit("План изменён после создания.")
    return folder, plan, json.loads(f.read_text()) if f.exists() else {}


def cmd_login(a) -> None:
    token = getpass.getpass("Вставьте ключ IQM (на экране его не будет видно) и нажмите Enter: ").strip()
    if not token:
        raise SystemExit("Ключ пустой, ничего не сохранено.")
    TOKEN.parent.mkdir(exist_ok=True)
    TOKEN.write_text(token, encoding="utf-8")
    print(f"Ключ сохранён в вашей папке пользователя: {TOKEN.parent}. Проверка связи:")
    cmd_device(a)


def cmd_device(a) -> None:
    m = backend(a.device)
    cost, edges = errors_of(m), edges_of(m)
    print(f"Связь есть. {a.device}: кубитов {m.num_qubits}, соединений {len(edges)}, средняя ошибка (чтение + связывание) {100 * np.mean(list(cost.values())):.1f} %.")
    paths = choose(edges, cost, 20)
    print(f"Поместится троек: {len(paths)}: " + ", ".join("–".join(f"QB{q + 1}" for q in p) for p in paths))


def cmd_plan(a) -> None:
    if (ROOT / a.name).exists():
        raise SystemExit("Опыт с таким именем уже есть. Выберите другое имя.")
    edges, cost = chip(a.device)
    plan = make(a.name, a.device, choose(edges, cost, a.triples), a.jobs, a.shots, a.seed if a.seed is not None else secrets.randbits(63))
    folder = ROOT / a.name
    folder.mkdir(parents=True)
    (folder / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    journal.write(folder, "plan", ["plan.json"], sha256_of_plan=plan["sha256"], device=plan["device"])
    print(f"План {a.name}: {len(plan['paths'])} троек Б1–А–Б2: " + ", ".join("–".join(f"QB{q + 1}" for q in p) for p in plan["paths"]))
    print(f"Заданий {a.jobs}: {2 * SLOTS} схем × {a.shots} запусков. Всего запусков {a.jobs * 2 * SLOTS * a.shots}. Одно задание: около {2 * SLOTS * a.shots * SECONDS_PER_RUN:.0f} с, {2 * SLOTS * a.shots * SECONDS_PER_RUN * CREDITS_PER_SECOND:.0f} кр. SHA-256 плана: {plan['sha256']}")


def cmd_simulate(a) -> None:
    _, plan, _ = files(a.name)
    prob, rng, jobs = exact(plan), np.random.default_rng(a.seed), list(range(plan["jobs"]))
    print(f"СИМУЛЯТОР, искусственный эффект: {a.test}, {100 * a.size:g} %. Это проверка программы, не результат опыта.\n")
    print(report(plan, analyse(plan, [moments.draw(plan, prob, j, rng, a.test, a.size) for j in jobs], jobs)))


def closed(folder: Path) -> bool:
    return any(x["event"] in ("closed", "result") for x in journal.lines(folder))


def cmd_close(a) -> None:
    folder, plan, sent = files(a.name)
    if closed(folder) or not sent:
        raise SystemExit("Закрывать нечего.")
    journal.write(folder, "closed", sent=len(sent), planned=plan["jobs"], reason="credits")
    print(f"Отправка закрыта: {len(sent)} заданий из {plan['jobs']}. Теперь можно считать итог.")


def cmd_submit(a, prepare=circuits, count: int = 2 * SLOTS, keys: list[str] | None = None) -> None:
    """``keys``: names of the parts, if the jobs of the plan are sent in parts; a part that failed has no records and is sent once more"""
    folder, plan, sent = files(a.name)
    if plan["device"].startswith("fake_"):
        raise SystemExit("Это план для симулятора, отправлять его некуда.")
    left = [k for k in keys if "failed" in sent.get(k, {"failed": 1})] if keys else [str(j) for j in range(plan["jobs"]) if str(j) not in sent]
    if closed(folder):
        raise SystemExit("Отправка по этому плану закрыта.")
    if not left:
        raise SystemExit("Уже отправлено.")
    journal.committed()
    key, m = left[0], backend(plan["device"])
    if input(f"Отправить на IQM {plan['device']} одно задание: {count} схем × {plan['shots']} запусков? Напишите «да»: ").strip().lower() != "да":
        raise SystemExit("Ничего не отправлено.")
    from qiskit import qpy

    batch, names = prepare(plan, key if keys else int(key), m.num_qubits), [f"circuits_{key}.qpy.gz"]
    with gzip.open(folder / names[0], "wb") as f:
        qpy.dump(batch, f)
    state = calibration(m, folder / f"calibration_{key}.json.gz")
    if state["calibration"]:
        names.append(f"calibration_{key}.json.gz")
    journal.write(folder, "sending", names, job=key, device=plan["device"], shots=plan["shots"], state=state)
    job = m.run(batch, shots=plan["shots"])
    sent[key] = {"id": str(job.job_id())}
    (folder / "jobs.json").write_text(json.dumps(sent, indent=1))
    journal.write(folder, "sent", job=key)
    print(f"задание {key}: отправлено")


def cmd_fetch(a, keep=pack, count: int | None = 2 * SLOTS) -> None:
    folder, plan, sent = files(a.name)
    waiting = {k: r for k, r in sent.items() if "done" not in r and "failed" not in r}
    m = backend(plan["device"]) if waiting else None
    for k, r in waiting.items():
        job = m.retrieve_job(r["id"])
        state = job.status().name
        print(f"задание {k}: {state}")
        if state in ("ERROR", "CANCELLED"):
            r["failed"] = state
            journal.write(folder, "failed", job=k, state=state)
        elif state == "DONE":
            answer = job.result()
            raw = keep(plan, int(k), [answer.get_memory(i) for i in range(count)]) if count else keep(plan, k, answer)
            np.savez_compressed(folder / f"raw_{k}.npz", **raw)
            r["done"] = True
            marks = {}
            try:                                                                               # the records are safe, the marks of time are only for information
                marks = {str(getattr(e, "status", i)): str(getattr(e, "timestamp", e)) for i, e in enumerate(answer.timeline)}
            except Exception as e:                                                             # noqa: BLE001
                marks = {"not recorded": type(e).__name__}
            journal.write(folder, "received", [f"raw_{k}.npz"], job=k, timeline=marks)
            print("   сохранено; отметки времени: " + ", ".join(f"{x} {y[11:23]}" for x, y in marks.items()))
        (folder / "jobs.json").write_text(json.dumps(sent, indent=1))


def records(folder: Path, plan: dict, jobs: list[int]) -> list[dict]:
    return [dict(np.load(folder / f"raw_{j}.npz")) for j in jobs]


def cmd_analyse(a, compute=analyse, write=report) -> None:
    folder, plan, sent = files(a.name)
    state = [sent.get(str(j), {}) for j in range(plan["jobs"]) if str(j) in sent or not closed(folder)]
    if not all("done" in r or "failed" in r for r in state) or not any("done" in r for r in state):
        raise SystemExit("Итог считается один раз, когда готовы все задания.")
    jobs = [j for j in range(plan["jobs"]) if "done" in sent.get(str(j), {})]
    r = compute(plan, records(folder, plan, jobs), jobs)
    (folder / "result.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    (folder / "result.txt").write_text(write(plan, r), encoding="utf-8")
    journal.write(folder, "result", ["result.json", "result.txt"], jobs=jobs)
    print(write(plan, r))


def cmd_again(a) -> None:
    """The result once more from published records; needs only numpy"""
    folder = Path(a.name)
    plan, old = (json.loads((folder / f).read_text(encoding="utf-8")) for f in ("plan.json", "result.json"))
    jobs = [j for j in range(plan["jobs"]) if (folder / f"raw_{j}.npz").exists()]
    r = analyse(plan, records(folder, plan, jobs), jobs)
    same = r["verdict"] == old["verdict"] and all(math.isclose(r[k][n][q]["p"], old[k][n][q]["p"], abs_tol=0.004) for k in ("with a link", "without a link") if k in old for n in LINKED for q in trio.QUESTIONS) and r.get("verdict_moments") == old.get("verdict_moments")
    print(report(plan, r) + ("\n\nПересчёт совпал с опубликованным итогом." if same else "\n\nПересчёт НЕ совпал с опубликованным итогом."))
    raise SystemExit(not same)


def main() -> None:
    p = argparse.ArgumentParser(prog="holo_quant.qhkc_iqm.trio", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="command", required=True)
    for name, f in (("login", cmd_login), ("device", cmd_device)):
        q = s.add_parser(name)
        q.add_argument("--device", default="garnet")
        q.set_defaults(run=f)
    q = s.add_parser("plan")
    q.add_argument("name")
    q.add_argument("--device", default="garnet")
    q.add_argument("--triples", type=int, default=20)
    q.add_argument("--jobs", type=int, default=1)
    q.add_argument("--shots", type=int, default=500, help="запусков каждой схемы")
    q.add_argument("--seed", type=int)
    q.set_defaults(run=cmd_plan)
    q = s.add_parser("simulate")
    q.add_argument("name")
    q.add_argument("--test", choices=("none", "turn", "read", "crosstalk", "clumps", "together", "earlier", "number"), default="none")
    q.add_argument("--size", type=float, default=0.02)
    q.add_argument("--seed", type=int, default=1)
    q.set_defaults(run=cmd_simulate)
    for name, f in (("submit", cmd_submit), ("fetch", cmd_fetch), ("close", cmd_close), ("analyse", cmd_analyse), ("again", cmd_again)):
        q = s.add_parser(name)
        q.add_argument("name")
        q.set_defaults(run=f)
    a = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    a.run(a)


if __name__ == "__main__":
    main()
