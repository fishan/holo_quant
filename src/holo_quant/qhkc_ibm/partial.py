"""Fifth own experiment: partly linked pairs. B1 and B2 agree from birth, and we ask whether turning A1 and A2 changes their agreement. The owner's idea.

    python -m holo_quant.qhkc_ibm.partial plan NAME --device D     simulate NAME [--test answer|crosstalk --size S]     submit NAME     fetch NAME     analyse NAME

A fully linked pair gives B = 0 or 1 evenly, so B1 and B2 agree by chance (50 %). A partly linked pair sqrt(1 - q) |00> + sqrt(q) |11> gives B = 0 more often: Bob has a point of reference that
is known in advance, and the link with A is still there.

    q = 0       not linked       B1 = B2 always        control: the same pulses, only virtual phases differ
    q = 0.10    link 60 %        B1 = B2 in 82 %
    q = 0.25    link 87 %        B1 = B2 in 62.5 %     (ideal particles)

Pairs stay pairs: A1 is turned (by 90 degrees) or not, A2 independently, at the same moment; neither is measured. Then B1 and B2 are read at the same moment and compared with each other only.
The strength of the link and B's direction (z, or x in one third of the slots) are common to all pairs of a slot, so every two of the pairs can be compared. In the last of 40 repetitions A is
measured as well: this shows the link and is not used for the question.

Rules, fixed before any run. A pair counts if |E(z, z)| + |E(x, x)| > 1 by two standard errors for both partly linked kinds (at most 1 without a link; the short run does not allow three). Four
statistics for each kind of link and direction: effect of one turn and joint effect of both turns on the agreement, for every couple of pairs and on average. Reference: the turns are reshuffled
among the slots of the same kind (the plan's own randomisation), so any other scatter of the slots is taken into account. The largest standardised statistic gives one p-value; a signal is p < 0.01.
It is crosstalk if the unlinked pairs give it too.
"""
from __future__ import annotations

import argparse
import json
import math
import secrets
import sys
from itertools import combinations

import numpy as np

from . import __main__ as program, keyed, plan as planning, response

LINKS, REPEATS, PAUSE, OVERHEAD, ALPHA = (0.0, 0.10, 0.25), 40, 3e-5, 3.2, 0.01
KINDS = np.array([(k, b) for k in range(3) for b in ("z", "z", "x")], dtype=object)
SLOTS = 32 * len(KINDS)
AXIS = ("z", "x")


def source(q: float) -> tuple[float, float]:
    """(phi, beta): sx rz(phi) sx rz(beta) |0> = sqrt(1 - q) |0> + sqrt(q) |1>"""
    sx = np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]]) / 2
    phi = math.pi - 2 * math.asin(math.sqrt(q))
    v = sx @ np.diag([np.exp(-0.5j * phi), np.exp(0.5j * phi)]) @ sx @ np.array([1, 0])
    if abs(abs(v[1]) ** 2 - q) > 1e-9:
        raise ValueError(q)
    return phi, 0.0 if q == 0 else float(np.angle(v[0]) - np.angle(v[1]))


def make(name: str, device: str, paths, jobs: int, rounds: int, seed: int) -> dict:
    """kind[job][slot] = [link, direction of B], turn[job][slot][pair] = 0 / 1"""
    rng, kinds, turns = np.random.default_rng(seed), [], []
    for _ in range(jobs):
        order = rng.permutation(np.repeat(np.arange(len(KINDS)), 32))
        kind = np.array([(k, AXIS.index(b)) for k, b in KINDS])[order]
        t = np.zeros((SLOTS, len(paths)), int)
        for k in range(len(LINKS)):
            for b in (0, 1):
                m = np.nonzero((kind == (k, b)).all(1))[0]
                for g in range(len(paths)):
                    t[m, g] = rng.permutation(np.repeat([0, 1], len(m) // 2))
        kinds.append(kind.tolist())
        turns.append(t.tolist())
    body = {"name": name, "device": device, "kind_of_plan": "partial", "paths": [list(map(int, p)) for p in paths], "links": list(LINKS), "jobs": jobs, "rounds": rounds, "seed": seed, "kind": kinds, "turn": turns}
    return {**body, "sha256": planning.digest(body)}


# ====================================================================== circuit: one, with parameters
def build(plan: dict, qubits: int, repeats: int = REPEATS, measure: bool = True):
    """Parameters in the order: source phi and beta, B's alpha and phi (common to all pairs), then alpha and phi of A for every pair."""
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit.circuit import Parameter

    from .circuits import cx

    paths = plan["paths"]
    used, common = [q for p in paths for q in p], [Parameter(n) for n in ("source_phi", "source_beta", "bob_alpha", "bob_phi")]
    alice = [[Parameter(f"alice{g:02d}_{n}") for n in ("alpha", "phi")] for g in range(len(paths))]
    c = QuantumCircuit(QuantumRegister(qubits, "q"), ClassicalRegister(len(paths) * repeats, "b"), ClassicalRegister(len(paths), "a"))
    for r in range(repeats):
        for _ in range(2):
            c.reset(used)
            c.barrier(used)
        for path in paths:
            m = len(path) // 2
            c.sx(path[m])
            c.rz(common[0], path[m])
            c.sx(path[m])
            c.rz(common[1], path[m])
            cx(c, path[m], path[m + 1])
            for x, y in [*zip(path[m + 1:], path[m + 2:]), *zip(path[m::-1], path[m - 1::-1])]:
                cx(c, x, y)
                cx(c, y, x)
        c.barrier(used)                                                                      # the pairs are linked and separate from here on
        for path, (alpha, phi) in zip(paths, alice):
            for q, one, two in ((path[0], alpha, phi), (path[-1], common[2], common[3])):
                c.rz(one, q)
                c.sx(q)
                c.rz(two, q)
                c.sx(q)
        c.barrier(used)
        if measure:
            for g, path in enumerate(paths):
                c.measure(path[-1], c.cregs[0][g * repeats + r])
                if r == repeats - 1:
                    c.measure(path[0], c.cregs[1][g])
            c.barrier(used)
    return c, common + [p for row in alice for p in row]


def values(plan: dict, job: int) -> np.ndarray:
    """[slot, parameter]"""
    turn, rows = np.array([response.phases(a) for a in AXIS]), []
    for (k, b), t in zip(plan["kind"][job], plan["turn"][job]):
        rows.append([*source(plan["links"][k]), *turn[b], *turn[np.array(t)].ravel()])
    return np.array(rows)


# ====================================================================== records
def summarise(z: np.ndarray) -> np.ndarray:
    """z [run, pair] = +1 / -1 -> mean of z_g z_h; the diagonal holds the mean of z_g."""
    out = (z.T @ z) / len(z)
    np.fill_diagonal(out, z.mean(0))
    return out


def reduce(b: np.ndarray, a: np.ndarray, pairs: int, repeats: int = REPEATS) -> dict:
    """BitArray data [slot, round, byte]"""
    bits = keyed.unpack(b, pairs * repeats).reshape(*b.shape[:2], pairs, repeats)
    z = 1 - 2 * bits.transpose(0, 1, 3, 2).astype(np.float32)
    alice = 1 - 2 * keyed.unpack(a, pairs).astype(np.float32)
    return {"agree": np.array([summarise(x[:, :-1].reshape(-1, pairs)) for x in z]), "link": (alice * z[:, :, -1]).mean(1), "runs": np.array(b.shape[1] * (repeats - 1)), "rounds": np.array(b.shape[1])}


# ====================================================================== analysis
def linked(plan: dict, data: list[dict], jobs: list[int]) -> list[list[dict]]:
    """[link][pair]: |E(z, z)| + |E(x, x)| from the last repetition"""
    kind, turn, e = np.concatenate([plan["kind"][j] for j in jobs]), np.concatenate([plan["turn"][j] for j in jobs]), np.concatenate([d["link"] for d in data])
    rounds, out = int(data[0]["rounds"]), []
    for k in range(len(LINKS)):
        row = []
        for g in range(turn.shape[1]):
            v = [e[(kind == (k, b)).all(1) & (turn[:, g] == b), g] for b in (0, 1)]
            m = [float(x.mean()) for x in v]
            row.append({"witness": abs(m[0]) + abs(m[1]), "se": math.sqrt(sum((1 - q ** 2) / (len(x) * rounds) for q, x in zip(m, v)))})
        out.append(row)
    return out


def strata(plan: dict, jobs: list[int], k: int, b: int) -> list[np.ndarray]:
    return [np.nonzero((np.array(plan["kind"][j]) == (k, b)).all(1))[0] for j in jobs]


def effects(y: np.ndarray, s: np.ndarray, first: np.ndarray, second: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """y [slot, couple], s [slot, pair] = +1 turned / -1 not: effect of a single turn [2 couples] and of both turns [couple] on the share of agreement"""
    m = s.T @ y / len(y)
    c = np.arange(y.shape[1])
    return np.concatenate([m[first, c], m[second, c]]), (s[:, first] * s[:, second] * y).mean(0)


def test(plan: dict, data: list[dict], jobs: list[int], pairs: list[int], links, draws: int = 1000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    couples = np.array(list(combinations(range(len(pairs)), 2)))
    first, second = couples.T
    real, null, places = [], [], []
    for k in links:
        for b in (0, 1):
            y, s = [], []
            for d, j, m in zip(data, jobs, strata(plan, jobs, k, b)):
                v = d["agree"][np.ix_(m, pairs, pairs)][:, first, second]
                y.append(v - v.mean(0))
                s.append(2.0 * np.array(plan["turn"][j])[np.ix_(m, pairs)] - 1)

            def statistics(turns) -> list[float]:
                one, both = effects(np.concatenate(y), np.concatenate(turns), first, second)
                return [float((one ** 2).sum()), float(one.mean()), float((both ** 2).sum()), float(both.mean())]

            real.append(statistics(s))
            null.append([statistics([rng.permuted(x, axis=0) for x in s]) for _ in range(draws)])
            places.append((k, b))
    every = np.concatenate([np.array(real)[:, None], np.array(null)], 1)                     # [place, real and draws, 4]: the real one is standardised together with the draws, which keeps the test exact
    sd = every.std(1)
    every = (every - every.mean(1, keepdims=True)) / np.where(sd > 1e-15, sd, np.inf)[:, None]  # no scatter at all (ideal unlinked particles): nothing to say
    every[..., 1::2] = np.abs(every[..., 1::2])
    largest = every.max((0, 2))
    return {"p": float((largest >= largest[0]).mean()), "largest": float(largest[0]),
            "places": [{"link": LINKS[k], "direction": AXIS[b], "one_turn": [float(r[1]), float(e[1])], "both_turns": [float(r[3]), float(e[3])]} for (k, b), r, e in zip(places, real, sd)]}


def shares(plan: dict, data: list[dict], jobs: list[int], pairs: list[int], k: int, b: int) -> list[dict]:
    """Share of B1 = B2 for every combination of turns; every couple of pairs is taken in both orders."""
    total, n = np.zeros((2, 2)), np.zeros((2, 2))
    for d, j, m in zip(data, jobs, strata(plan, jobs, k, b)):
        t = np.array(plan["turn"][j])
        for g, h in combinations(pairs, 2):
            for q in m:
                v = (1 + d["agree"][q, g, h]) / 2
                for x, y in ((t[q, g], t[q, h]), (t[q, h], t[q, g])):
                    total[x, y] += v / 2
                    n[x, y] += 0.5
    return [{"turned": [x, y], "share": float(total[x, y] / n[x, y])} for x in (0, 1) for y in (0, 1)]


def analyse(plan: dict, data: list[dict], jobs: list[int], draws: int = 1000) -> dict:
    if planning.digest(plan) != plan["sha256"]:
        raise ValueError("the plan was changed after it had been made")
    w = linked(plan, data, jobs)
    good = [g for g in range(len(plan["paths"])) if all(w[k][g]["witness"] - 2 * w[k][g]["se"] > 1 for k in (1, 2))]
    out = {"link": w, "linked": good, "runs_per_pair": int(sum(d["runs"] for d in data) * SLOTS)}
    if len(good) < 2:
        return {**out, "verdict": "no linked pairs"}
    out["partly linked"], out["not linked"] = test(plan, data, jobs, good, (1, 2), draws), test(plan, data, jobs, good, (0,), draws, 1)
    out["shares"] = {f"{LINKS[k]:g}": shares(plan, data, jobs, good, k, 0) for k in range(3)}
    a, b = out["partly linked"]["p"], out["not linked"]["p"]
    out["verdict"] = "nothing" if a >= ALPHA else "crosstalk" if b < ALPHA else "unexplained"
    return out


TEXT = {"nothing": "Совпадение Б1 и Б2 НЕ меняется от поворотов А1 и А2.",
        "crosstalk": "Совпадение Б1 и Б2 меняется, но то же видно и у несвязанных пар: это помеха чипа.",
        "unexplained": "Совпадение Б1 и Б2 меняется от поворотов А1 и А2, у несвязанных пар этого не видно. НЕОБЪЯСНЁННЫЙ СИГНАЛ, ещё не открытие: повторить на других кубитах и другой машине.",
        "no linked pairs": "Связь не подтверждена, проверка невозможна."}


def report(plan: dict, r: dict) -> str:
    L = [f"Опыт {plan['name']} на {plan['device']}: измерений второй частицы на пару {r['runs_per_pair']}.", "", TEXT[r["verdict"]], "", f"Частичная связь подтверждена у {len(r['linked'])} пар из {len(plan['paths'])} (сумма двух корреляций больше 1):"]
    L += [f"  кубиты {p[0]}–{p[-1]}: " + ", ".join(f"{r['link'][k][g]['witness']:.2f} ± {r['link'][k][g]['se']:.2f}" for k in (1, 2)) + ("" if g in r["linked"] else "   НЕ зачтена") for g, p in enumerate(plan["paths"])]
    if "shares" in r:
        L += ["", "Как часто Б1 = Б2 (направление z):", f"  {'доля |11> в паре':<20}{'не поворачивали':<18}{'повернули одну':<18}повернули обе"]
        for q, v in r["shares"].items():
            x = {tuple(i["turned"]): 100 * i["share"] for i in v}
            L.append(f"  {float(q):<20.2f}{x[0, 0]:<18.2f}{(x[0, 1] + x[1, 0]) / 2:<18.2f}{x[1, 1]:.2f} %")
        for name, label in (("partly linked", "Частично связанные пары"), ("not linked", "Несвязанные пары (контроль)")):
            L += ["", f"{label}: p = {r[name]['p']:.3g} (порог {ALPHA})"]
            L += [f"  |11> {q['link']:.2f}, направление {q['direction']}: один поворот меняет совпадение на {100 * q['one_turn'][0]:+.3f} ± {100 * q['one_turn'][1]:.3f} %, совместно {100 * q['both_turns'][0]:+.3f} ± {100 * q['both_turns'][1]:.3f} %"
                  for q in r[name]["places"]]
    return "\n".join(L)


# ====================================================================== simulation
def exact(plan: dict, device=None) -> np.ndarray:
    """P(A, B) [pair, link, turn of A, direction of B, A, B] of the real circuit with one repetition, with the gate and reading errors of a processor model"""
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel

    noise = NoiseModel.from_backend(device) if device else None
    sim, circuits = AerSimulator(method="density_matrix", noise_model=noise), []
    reading = {e["gate_qubits"][0][0]: np.array(e["probabilities"]) for e in noise.to_dict()["errors"] if e["type"] == "roerror"} if noise else {}
    turn = [response.phases(a) for a in AXIS]
    for path in plan["paths"]:
        c, par = build({"paths": [path]}, max(path) + 1, 1, measure=False)
        c.save_probabilities([path[0], path[-1]], label="p")
        circuits += [c.assign_parameters(dict(zip(par, (*source(q), *turn[b], *turn[a])))) for q in LINKS for a in (0, 1) for b in (0, 1)]
    r = sim.run(circuits, shots=1).result()
    if not r.success:
        raise SystemExit(r.status)
    p = np.array([r.data(k)["p"].reshape(2, 2).T for k in range(len(circuits))]).reshape(len(plan["paths"]), len(LINKS), 2, 2, 2, 2)
    return np.stack([np.einsum("...xy,xu,yv->...uv", x, *(reading.get(q, np.eye(2)) for q in (path[0], path[-1]))) for x, path in zip(p, plan["paths"])])


def draw(plan: dict, prob: np.ndarray, job: int, rng, effect: str = "none", size: float = 0.0) -> dict:
    """``effect``: B = 0 becomes rarer by ``size`` when its own A is turned; 'answer' only with a link, 'crosstalk' always."""
    kind, turn, n = np.array(plan["kind"][job]), np.array(plan["turn"][job]), plan["rounds"] * (REPEATS - 1)
    agree, link = [], []
    for (k, b), t in zip(kind, turn):
        p = prob[np.arange(len(t)), k, t, b]                                                 # [pair, A, B]
        zero = p[..., 0].sum(-1) - size * t * (effect == "crosstalk" or effect == "answer" and k > 0)
        agree.append(summarise(np.where(rng.random((n, len(t))) < zero, 1, -1).astype(np.float32)))
        e = p[:, 0, 0] + p[:, 1, 1] - p[:, 0, 1] - p[:, 1, 0]
        link.append(2 * rng.binomial(plan["rounds"], np.clip((1 + e) / 2, 0, 1)) / plan["rounds"] - 1)
    return {"agree": np.array(agree), "link": np.array(link), "runs": np.array(n), "rounds": np.array(plan["rounds"])}


# ====================================================================== commands
def files(name: str):
    folder, plan = program.load(name)
    if plan.get("kind_of_plan") != "partial":
        raise SystemExit("Это план другого опыта.")
    f = folder / "jobs.json"
    return folder, plan, json.loads(f.read_text()) if f.exists() else {}


def cmd_plan(a) -> None:
    if (program.ROOT / a.name).exists():
        raise SystemExit("Опыт с таким именем уже есть. Выберите другое имя.")
    backend, paths, _ = keyed.choose(a.device, a.pairs)
    circuit, _ = build({"paths": paths}, backend.num_qubits)
    slot = circuit.estimate_duration(backend.target, unit="s") + PAUSE
    rounds = int((a.seconds / a.jobs - OVERHEAD) / slot / SLOTS)
    if rounds < 10:
        raise SystemExit("Слишком мало времени.")
    plan = make(a.name, a.device, paths, a.jobs, rounds, a.seed if a.seed is not None else secrets.randbits(63))
    plan["job_seconds"] = rounds * slot * SLOTS + OVERHEAD
    plan["sha256"] = planning.digest(plan)
    keyed.store(plan)
    print(f"План {a.name}: {len(paths)} пар ({len(paths) * (len(paths) - 1) // 2} сочетаний Б1–Б2): " + ", ".join(f"{p[0]}–{p[-1]}" for p in paths))
    print(f"Заданий {a.jobs}: {SLOTS} промежутков по {1e6 * slot:.0f} мкс × {rounds} кругов × {REPEATS} повторов; процессор {a.jobs * plan['job_seconds']:.1f} с.")
    print(f"Измерений на пару: {a.jobs * SLOTS * rounds * (REPEATS - 1)}. SHA-256 плана: {plan['sha256']}")


def cmd_simulate(a) -> None:
    _, plan, _ = files(a.name)
    prob, rng, jobs = exact(plan, program.fake_device(plan["device"]) if plan["device"].startswith("fake_") else None), np.random.default_rng(a.seed), list(range(plan["jobs"]))
    print(f"СИМУЛЯТОР, искусственный эффект: {a.test}, {100 * a.size:g} %. Это проверка программы, не результат опыта.\n")
    print(report(plan, analyse(plan, [draw(plan, prob, j, rng, a.test, a.size) for j in jobs], jobs)))


def cmd_submit(a) -> None:
    from qiskit_ibm_runtime import SamplerV2

    folder, plan, sent = files(a.name)
    if plan["device"].startswith("fake_"):
        raise SystemExit("Это план для симулятора, отправлять его некуда.")
    if sent:
        raise SystemExit("Уже отправлено.")
    s = keyed.allowed(plan["job_seconds"] * plan["jobs"], plan["jobs"], plan["device"])
    backend = s.backend(plan["device"])
    circuit, par = build(plan, backend.num_qubits)
    for j in range(plan["jobs"]):
        sampler = SamplerV2(mode=backend)
        o = sampler.options
        o.execution.rep_delay, o.execution.init_qubits, o.dynamical_decoupling.enable = PAUSE, False, False
        o.twirling.enable_gates = o.twirling.enable_measure = False
        o.max_execution_time = math.ceil(plan["job_seconds"] * 1.1)
        job = sampler.run([(circuit, keyed.bind(circuit, par, values(plan, j)), plan["rounds"])])
        sent[str(j)] = {"id": job.job_id()}
        (folder / "jobs.json").write_text(json.dumps(sent, indent=1))
        print(f"задание {j}: {job.job_id()}")


def cmd_fetch(a) -> None:
    folder, plan, sent = files(a.name)
    s = program.service()
    for k, r in sent.items():
        if "used" in r or "failed" in r:
            continue
        job = s.job(r["id"])
        state = str(job.status())
        print(f"задание {k}: {state}")
        if state in ("ERROR", "CANCELLED"):
            r["failed"] = state
        elif state == "DONE":
            answer = job.result()
            np.savez_compressed(folder / f"raw_{k}.npz", b=answer[0].data.b.array, a=answer[0].data.a.array)
            r.update(program.timing(job, answer, SLOTS * plan["rounds"]), used=job.usage())
            print(f"   сохранено, использовано {r['used']:.0f} с")
        (folder / "jobs.json").write_text(json.dumps(sent, indent=1))


def cmd_analyse(a) -> None:
    folder, plan, sent = files(a.name)
    if not sent or not all("used" in r or "failed" in r for r in sent.values()) or not any("used" in r for r in sent.values()):
        raise SystemExit("Итог считается один раз, когда готовы все задания.")
    jobs = [int(k) for k, r in sent.items() if "used" in r]
    r = analyse(plan, [reduce(**dict(np.load(folder / f"raw_{j}.npz")), pairs=len(plan["paths"])) for j in jobs], jobs)
    (folder / "result.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    (folder / "result.txt").write_text(report(plan, r), encoding="utf-8")
    print(report(plan, r))


def main() -> None:
    p = argparse.ArgumentParser(prog="holo_quant.qhkc_ibm.partial", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="command", required=True)
    q = s.add_parser("plan")
    q.add_argument("name")
    q.add_argument("--device", required=True)
    q.add_argument("--pairs", type=int, default=14)
    q.add_argument("--jobs", type=int, default=1)
    q.add_argument("--seconds", type=float, default=6.5, help="время процессора на весь опыт")
    q.add_argument("--seed", type=int)
    q.set_defaults(run=cmd_plan)
    q = s.add_parser("simulate")
    q.add_argument("name")
    q.add_argument("--test", choices=("none", "answer", "crosstalk"), default="none")
    q.add_argument("--size", type=float, default=0.005)
    q.add_argument("--seed", type=int, default=1)
    q.set_defaults(run=cmd_simulate)
    for name, f in (("submit", cmd_submit), ("fetch", cmd_fetch), ("analyse", cmd_analyse)):
        q = s.add_parser(name)
        q.add_argument("name")
        q.set_defaults(run=f)
    a = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    a.run(a)


if __name__ == "__main__":
    main()
