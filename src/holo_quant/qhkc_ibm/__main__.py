"""Own experiment on an IBM quantum processor. Run with the separate environment: .venv/ibm/Scripts/python -m holo_quant.qhkc_ibm COMMAND

    login                 asks for the API key (not shown, stored by Qiskit in your user folder, never in this project)
    devices               processors and the free time left
    plan NAME --device D  chooses qubits, draws and seals the random plan, estimates the time
    simulate NAME         the whole path on a simulator, no account, no time used
    submit NAME --jobs K  sends the next K jobs; refuses anything but the free Open Plan and anything above the time left
    fetch NAME            collects finished jobs
    analyse NAME          verdict by the rules fixed in plan.py
"""
from __future__ import annotations

import argparse
import getpass
import json
import math
import secrets
import sys
from pathlib import Path

import numpy as np

from . import plan as planning, rhythm

ROOT = Path("datasets/results/ibm")
CHANNEL = "ibm_quantum_platform"


def service():
    from qiskit_ibm_runtime import QiskitRuntimeService

    return QiskitRuntimeService(channel=CHANNEL, plans_preference=["open"])


def fake_device(name: str):
    from qiskit_ibm_runtime.fake_provider import FakeProviderForBackendV2

    return FakeProviderForBackendV2().backend(name)


def free_seconds(s) -> float:
    """Seconds left; stops unless the active instance is certainly on the free plan."""
    kinds = {i["crn"]: str(i.get("plan", "")).lower() for i in s.instances()}
    if kinds.get(s.active_instance()) != "open":
        raise SystemExit("Активный тариф не Open Plan. Чтобы не потратить деньги, программа остановлена.")
    usage = s.usage()                                                                        # IBM counts in seconds or in resource units, 1 RU = 1 minute
    left = [usage[k] * unit for k, unit in (("usage_remaining_seconds", 1), ("usage_remaining_ru", 60)) if usage.get(k) is not None]
    if not left:
        raise SystemExit("IBM не сообщил остаток бесплатного времени, программа остановлена.")
    return float(min(left))


def load(name: str) -> tuple[Path, dict]:
    folder = ROOT / name
    plan = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
    if planning.digest(plan) != plan["sha256"]:
        raise SystemExit("План изменён после создания.")
    return folder, plan


def errors(backend) -> dict:
    """Reading error of a qubit plus its mean cz error."""
    target, out = backend.target, {}
    for q in range(backend.num_qubits):
        m = target["measure"].get((q,))
        z = [p.error for e, p in target["cz"].items() if q in e and p is not None and p.error is not None]
        out[q] = 9.0 if m is None or m.error is None or not z else m.error + 2 * float(np.mean(z)) + (9.0 if max(z) > 0.1 else 0.0)
    return out


def make_plan(a) -> None:
    if (ROOT / a.name).exists():
        raise SystemExit("Опыт с таким именем уже есть. План не перезаписывается, выберите другое имя.")
    if a.device.startswith("fake_"):
        backend = fake_device(a.device)
    else:
        backend = service().backend(a.device)
    if not {"cz", "sx", "rz", "x"} <= set(backend.operation_names):
        raise SystemExit("Процессор другого поколения: нужны вентили cz, sx, rz, x.")
    paths = planning.choose_paths(backend.coupling_map.get_edges(), errors(backend), a.pairs, a.steps)
    if a.jobs < 2 or len(paths) < 1:
        raise SystemExit("Нужны хотя бы два задания и одна пара.")
    circuits = sum(planning.PER_JOB.values())
    shots = int((a.seconds / a.jobs - 2) / (circuits * (a.rep_delay * 1e-6 + 6e-6)) // 10 * 10)
    if shots < 100:
        raise SystemExit("Слишком мало времени на одно задание.")
    plan = planning.make(a.name, a.device, paths, a.jobs, shots, a.rep_delay * 1e-6, a.seed if a.seed is not None else secrets.randbits(63))
    (ROOT / a.name).mkdir(parents=True)
    (ROOT / a.name / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    each = planning.seconds(circuits, shots, plan["rep_delay"])
    per_cell = a.jobs * planning.PER_JOB["silent"] / 4 * shots
    print(f"План {a.name}: {len(paths)} пар на расстоянии {a.steps}: " + ", ".join(f"{p[0]}–{p[-1]}" for p in paths))
    print(f"Заданий {a.jobs} по {circuits} схем × {shots} запусков, оценка {each:.0f} с на задание, всего {each * a.jobs:.0f} с.")
    print(f"Ожидаемая ошибка сдвига одной пары: {100 * math.sqrt(0.5 / per_cell):.3f} %.\nSHA-256 плана: {plan['sha256']}")


def probabilities(plan: dict, device=None) -> np.ndarray:
    """Exact P(A, B) of every pair, arm and setting; ``device``: a processor model whose gate and reading errors are included. Chains do not touch: one at a time."""
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel

    from .circuits import build

    noise = NoiseModel.from_backend(device) if device else None
    sim = AerSimulator(method="density_matrix", noise_model=noise)
    reading = {e["gate_qubits"][0][0]: np.array(e["probabilities"]) for e in noise.to_dict()["errors"] if e["type"] == "roerror"} if noise else {}
    width, circuits = max(q for p in plan["paths"] for q in p) + 1, []
    for path in plan["paths"]:
        for arm in range(len(planning.ARMS)):
            for i in range(4):
                c = build({"paths": [path], "order": [[[[arm, i]]]]}, 0, 0, width)
                c.data = [x for x in c.data if x.operation.name != "measure"]
                c.save_probabilities([path[0], path[-1]], label="p")
                circuits.append(c)
    result = sim.run(circuits, shots=1).result()
    if not result.success:
        raise SystemExit(result.status)
    out = np.array([result.data(k)["p"].reshape(2, 2).T for k in range(len(circuits))]).reshape(len(plan["paths"]), len(planning.ARMS), 4, 2, 2)      # first saved qubit = lowest bit
    for g, path in enumerate(plan["paths"]):
        ra, rb = (reading.get(q, np.eye(2)) for q in (path[0], path[-1]))
        out[g] = np.einsum("...xy,xu,yv->...uv", out[g], ra, rb)
    for arm in ("silent", "product"):
        k = planning.ARMS.index(arm)
        out[:, k] = np.stack([out[:, k].sum(-2), np.zeros_like(out[:, k, :, 0])], axis=-2)
    return out


def draw(plan: dict, prob: np.ndarray, jobs: int, rng, test: str = "none", size: float = 0.01) -> np.ndarray:
    """Random counts; ``test`` moves B by ``size`` for a = 1: 'channel' only with entanglement, 'crosstalk' also without."""
    order = np.array(plan["order"][:jobs]).transpose(0, 2, 1, 3)
    p = prob[np.arange(order.shape[2]), order[..., 0], order[..., 1]]
    hit = {"none": (), "channel": ("silent", "both"), "crosstalk": ("silent", "both", "product")}[test]
    m = np.isin(order[..., 0], [planning.ARMS.index(x) for x in hit]) & (order[..., 1] % 2 == 1)
    move = 2 * size * m[..., None] * p[..., 1]                                                  # about half of the shots are in B = 1
    p = np.stack([p[..., 0] + move, p[..., 1] - move], axis=-1)
    return rng.multinomial(plan["shots"], (p / p.sum((-1, -2), keepdims=True)).reshape(*p.shape[:3], 4)).reshape(p.shape)


def draw_runs(plan: dict, prob: np.ndarray, job: int, rng, hertz: float = 0.0, size: float = 0.02) -> np.ndarray:
    """Runs of one job in order [circuit, pair, run], value A + 2 B; with ``hertz`` B follows a rhythm in the entangled silent circuits with a = 1."""
    order = np.array(plan["order"][job]).transpose(1, 0, 2)
    p = prob[np.arange(order.shape[1]), order[..., 0], order[..., 1]]
    one = np.repeat(p[..., 1].sum(-1)[..., None], plan["shots"], -1)
    if hertz:
        m = (order[..., 0] == 0) & (order[..., 1] % 2 == 1)
        t = (np.arange(plan["shots"]) * len(order) + np.arange(len(order))[:, None, None]) * rhythm.NOMINAL_PERIOD
        one += size * m[..., None] * np.cos(2 * np.pi * (hertz * t + rng.random()))
    b = rng.random(one.shape) < one
    given = p[..., 1, :] / np.maximum(p.sum(-2), 1e-12)                                       # P(A = 1 | B)
    a = rng.random(one.shape) < np.where(b, given[..., 1:], given[..., :1])
    return (a + 2 * b).astype(np.uint8)


def count(runs: np.ndarray) -> np.ndarray:
    """[circuit, pair, run] -> [circuit, pair, A, B]"""
    return np.stack([(runs == v).sum(-1) for v in range(4)], -1).reshape(*runs.shape[:2], 2, 2).swapaxes(-1, -2)


def result(plan: dict, jobs: list[int], counts, z: dict) -> tuple[dict, str]:
    """z: {job: amplitudes}; jobs whose time marks are unusable are missing in it."""
    r = planning.analyse(plan, np.array(counts), jobs)
    timed = sorted(z)
    r["rhythm"] = rhythm.analyse(plan, np.array([z[j] for j in timed]), timed, r["entangled"])
    return r, planning.report(plan, r) + "\n" + rhythm.report(r["rhythm"])


def simulate(a) -> None:
    _, plan = load(a.name)
    fake = plan["device"].startswith("fake_")
    prob, rng, counts, z = probabilities(plan, fake_device(plan["device"]) if fake else None), np.random.default_rng(a.seed), [], {}
    jobs = list(range(len(plan["order"])))
    shifted = draw(plan, prob, len(jobs), rng, a.test) if a.test in ("channel", "crosstalk") else None
    for j in jobs:
        runs = draw_runs(plan, prob, j, rng, rhythm.SCHUMANN[0] if a.test == "rhythm" else 0.0)
        counts.append(count(runs) if shifted is None else shifted[j])
        z[j] = rhythm.amplitudes(runs >> 1, rhythm.NOMINAL_PERIOD)
    what = {"none": "", "channel": ", искусственный сдвиг 1 % только при запутанности", "crosstalk": ", искусственный сдвиг 1 % при любой паре", "rhythm": ", искусственный ритм 7,83 Гц размахом 2 %"}[a.test]
    print(f"СИМУЛЯТОР ({'с шумами модели чипа' if fake else 'без шумов'}){what}. Это проверка программы, не результат опыта.\n")
    print(result(plan, jobs, counts, z)[1])


def submit(a) -> None:
    from qiskit_ibm_runtime import SamplerV2

    from .circuits import build

    folder, plan = load(a.name)
    if plan["device"].startswith("fake_"):
        raise SystemExit("Это план для симулятора, отправлять его некуда.")
    sent = json.loads((folder / "jobs.json").read_text()) if (folder / "jobs.json").exists() else []
    todo = list(range(len(sent), min(len(sent) + a.jobs, len(plan["order"]))))
    if not todo:
        raise SystemExit("Все задания уже отправлены.")
    s = service()
    left, circuits = free_seconds(s), len(plan["order"][0][0])
    each = planning.seconds(circuits, plan["shots"], plan["rep_delay"])
    waiting = sum(1 for r in sent if "failed" not in r and not (folder / f"runs_{r['job']}.npz").exists())
    print(f"Бесплатного времени осталось {left:.0f} с; эти задания займут около {each * len(todo):.0f} с, ещё не забрано {waiting}.")
    if each * 1.15 * (len(todo) + waiting) > left:
        raise SystemExit("Времени не хватает, ничего не отправлено.")
    if input(f"Отправить {len(todo)} заданий на {plan['device']}? Напишите «да»: ").strip().lower() != "да":
        raise SystemExit("Ничего не отправлено.")
    backend = s.backend(plan["device"])
    for j in todo:
        sampler = SamplerV2(mode=backend)
        sampler.options.execution.rep_delay = plan["rep_delay"]
        sampler.options.execution.init_qubits = True
        sampler.options.dynamical_decoupling.enable = False
        sampler.options.twirling.enable_gates = sampler.options.twirling.enable_measure = False
        sampler.options.max_execution_time = math.ceil(each * 1.5) + 10
        job = sampler.run([build(plan, j, k, backend.num_qubits) for k in range(circuits)], shots=plan["shots"])
        sent.append({"job": j, "id": job.job_id()})
        (folder / "jobs.json").write_text(json.dumps(sent, indent=1))                         # after every job: nothing is sent twice
        print(f"задание {j}: {job.job_id()}")


def to_runs(answer, pairs: int) -> np.ndarray:
    """[circuit, pair, run], value A + 2 B, in the order in which IBM returns the runs."""
    return np.array([[getattr(r.data, f"c{g}").array[:, 0] for g in range(pairs)] for r in answer], dtype=np.uint8)


def timing(job, answer, runs: int) -> dict:
    """IBM's own marks: period of the runs, number of uninterrupted blocks, start."""
    blocks = getattr(answer.metadata.get("executor"), "chunk_timing", None) or []
    return {"period": job.metrics()["circuits_execution_time_ns"] * 1e-9 / runs, "blocks": len(blocks), "start": blocks[0].start.isoformat() if blocks else None,
            "seconds": sum((b.stop - b.start).total_seconds() for b in blocks)}


def fetch(a) -> None:
    folder, plan = load(a.name)
    if not (folder / "jobs.json").exists():
        raise SystemExit("Заданий ещё не отправляли.")
    s = service()
    sent = json.loads((folder / "jobs.json").read_text())
    for r in sent:
        f = folder / f"runs_{r['job']}.npz"
        if f.exists() and "period" in r or "failed" in r:
            continue
        job = s.job(r["id"])
        state = str(job.status())
        print(f"задание {r['job']}: {state}")
        if state in ("ERROR", "CANCELLED"):                                                  # excluded for good, before any result is seen
            r["failed"] = state
            (folder / "jobs.json").write_text(json.dumps(sent, indent=1))
        if state == "DONE":
            answer = job.result()
            if not f.exists():
                np.savez_compressed(f, runs=to_runs(answer, len(plan["paths"])))
            r.update(timing(job, answer, len(plan["order"][0][0]) * plan["shots"]))
            (folder / "jobs.json").write_text(json.dumps(sent, indent=1))
            print(f"   сохранено, использовано {job.usage():.0f} с")


def analyse(a) -> None:
    folder, plan = load(a.name)
    jobs = [j for j in range(len(plan["order"])) if (folder / f"runs_{j}.npz").exists()]
    sent = {r["job"]: r for r in json.loads((folder / "jobs.json").read_text())} if (folder / "jobs.json").exists() else {}
    failed = [j for j, r in sent.items() if "failed" in r]
    if len(jobs) + len(failed) < len(plan["order"]) and not a.partial:
        raise SystemExit(f"Готово {len(jobs)} заданий из {len(plan['order'])}. Итог считается один раз, когда готовы все. Проверка запутанности: --partial.")
    if not jobs:
        raise SystemExit("Нет ни одного забранного задания.")
    counts, z = [], {}
    for j in jobs:
        runs = np.load(folder / f"runs_{j}.npz")["runs"]
        counts.append(count(runs))
        if not a.partial and sent[j].get("blocks") == 1:
            z[j] = rhythm.amplitudes(runs >> 1, sent[j]["period"])
    if a.partial:                                                                            # the main numbers stay hidden until the end
        r = planning.analyse(plan, np.array(counts), jobs, only_chsh=True)
        print("Промежуточная проверка: только запутанность, главный результат не показан.")
        print("\n".join(f"  кубиты {p[0]}–{p[-1]}: S = {c['S']:.3f} ± {c['se']:.3f}" for p, c in zip(plan["paths"], r["chsh"])))
        return
    r, text = result(plan, jobs, counts, z)
    (folder / "result.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    (folder / "result.txt").write_text(text, encoding="utf-8")
    if len(z) < len(jobs):
        print(f"Без отметок времени, для частот не использованы задания: {sorted(set(jobs) - set(z))}")
    print(text + (f"\nНе выполнены на стороне IBM и не учтены задания: {failed}" if failed else ""))


def login(_) -> None:
    from qiskit_ibm_runtime import QiskitRuntimeService

    key = getpass.getpass("Вставьте API-ключ IBM (на экране не появится) и нажмите Enter: ").strip()
    QiskitRuntimeService.save_account(token=key, channel=CHANNEL, plans_preference=["open"], set_as_default=True, overwrite=True)
    print(f"Ключ сохранён. Бесплатного времени: {free_seconds(service()):.0f} с.")


def devices(_) -> None:
    s = service()
    print(f"Бесплатного времени: {free_seconds(s):.0f} с.")
    for b in s.backends():
        q = b.status()
        print(f"  {b.name}: {b.num_qubits} кубитов, {'работает' if q.operational else 'недоступен'}, в очереди {q.pending_jobs}" + ("" if "cz" in b.operation_names else ", не подходит (нет cz)"))


def main() -> None:
    p = argparse.ArgumentParser(prog="holo_quant.qhkc_ibm", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="command", required=True)
    for name, f in (("login", login), ("devices", devices)):
        s.add_parser(name).set_defaults(run=f)
    q = s.add_parser("plan")
    q.add_argument("name")
    q.add_argument("--device", required=True)
    q.add_argument("--pairs", type=int, default=10)
    q.add_argument("--steps", type=int, default=4, choices=(2, 4, 6), help="расстояние между частицами по чипу")
    q.add_argument("--jobs", type=int, default=12, help="не меньше двух")
    q.add_argument("--seconds", type=float, default=480, help="время процессора на весь опыт")
    q.add_argument("--rep-delay", type=float, default=100, help="пауза между запусками, мкс")
    q.add_argument("--seed", type=int)
    q.set_defaults(run=make_plan)
    q = s.add_parser("simulate")
    q.add_argument("name")
    q.add_argument("--seed", type=int, default=1)
    q.add_argument("--test", choices=("none", "channel", "crosstalk", "rhythm"), default="none")
    q.set_defaults(run=simulate)
    q = s.add_parser("submit")
    q.add_argument("name")
    q.add_argument("--jobs", type=int, required=True)
    q.set_defaults(run=submit)
    q = s.add_parser("fetch")
    q.add_argument("name")
    q.set_defaults(run=fetch)
    q = s.add_parser("analyse")
    q.add_argument("name")
    q.add_argument("--partial", action="store_true")
    q.set_defaults(run=analyse)
    a = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    a.run(a)


if __name__ == "__main__":
    main()
