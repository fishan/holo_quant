"""Search over ALL frequencies in the records of the first own experiment (opyt1). Exploratory: the data were already used for the main question.

    python -m holo_quant.qhkc_ibm.sweep NAME --out reports/QHKC_ibm/NAME_sweep

A's settings followed one another at random, so they contain every rhythm at once. A job is one record of B with a run every 111.7 us, 160 slots in a round, 2240 rounds.

    tone    B carries a rhythm of an unknown frequency (0 - 4478 Hz) that depends on what is done to A: B's record x (+1 / -1 for a) is turned into a spectrum. Three widths of
            the rhythm: 0.025, 0.1 and 1 Hz. For single pairs, for all pairs (any phases) and for the sum of the pairs (one phase).
    echo    B repeats A's settings after an unknown delay of 0 - 159 slots (0 - 17.8 ms).
    filter  the same as echo, seen as a frequency response: 80 frequencies from 56 to 4478 Hz in steps of 56 Hz.

Every search is made twice: B as it is, and with the sign of B's basis. A delay of one slot or more links different pairs of particles, because the qubits are reset after every run: such a
signal would travel through the chip or an unknown memory, not through the entanglement of one pair.

Rules, fixed before the records are searched. p of the strongest candidate of each search is multiplied by the number of places searched (Bonferroni); then the smallest of the three is multiplied
by 3. A candidate is p < 0.01. It is NOT a finding: it needs a new run at exactly that frequency or delay. Control searches with the same rules: pairs without entanglement; settings of another job.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import chi2, gamma

from . import __main__ as program
from .plan import ALPHA, ARMS

WIDTHS = (1, 4, 40)                                                                       # neighbouring frequencies, 0.025 Hz apart
KINDS = ("single pair", "all pairs", "sum of pairs")


def prepare(runs: np.ndarray, order: np.ndarray, arm: str) -> tuple[np.ndarray, np.ndarray]:
    """runs [slot, pair, round] (B's bit), order [slot, pair, (arm, i)] -> record of B [pair, slot, round], mean of every slot removed, variance 1, zero outside the arm; and slot means
    [pair, slot] with the mean of the arm and basis removed, in units of their expected error."""
    use = (order[..., 0] == ARMS.index(arm)).T
    x = 1 - runs.transpose(1, 0, 2).astype(np.float32)
    mean = x.mean(-1)
    x = (x - mean[..., None]) * use[..., None]
    x /= np.sqrt((x ** 2).sum((1, 2), keepdims=True) / (use.sum(1)[:, None, None] * x.shape[-1]))
    basis, slot = order[..., 1].T // 2, np.zeros(mean.shape)
    for g in range(len(use)):
        for b in (0, 1):
            m = use[g] & (basis[g] == b)
            slot[g, m] = (mean[g, m] - mean[g, m].mean()) / np.sqrt(mean[g, m].mean() * (1 - mean[g, m].mean()) / x.shape[-1])
    return x, slot


def signs(order: np.ndarray, with_basis: bool) -> tuple[np.ndarray, np.ndarray]:
    """[pair, slot]: +1 / -1 for A's setting (0 in the calibration, where A is not transformed) and the sign of B's own basis."""
    a = np.where(order[..., 0] == ARMS.index("calibration"), 0, 2 * (order[..., 1] % 2) - 1).T.astype(np.float32)
    return a, (2 * (order[..., 1] // 2) - 1).T.astype(np.float32) if with_basis else np.ones_like(a)


def spectra(x: np.ndarray, sign: np.ndarray) -> np.ndarray:
    """Power [pair + 1, frequency] of the record multiplied by the signs; the last row is the sum of the pairs. Mean 1 without a signal."""
    pairs, slots, rounds = x.shape
    y = (x * sign[..., None]).transpose(0, 2, 1).reshape(pairs, -1)                           # order of time: round, slot
    norm = (y ** 2).sum(1)
    f = np.fft.rfft(y, axis=1)[:, 1:-1]
    total = f.sum(0)
    return np.concatenate([np.abs(f) ** 2 / norm[:, None], (np.abs(total) ** 2 / norm.sum())[None]])


def tone(power: np.ndarray, jobs: int, hertz: float) -> dict:
    """power: sum over jobs of spectra(). Strongest place of every kind and width."""
    found, places = [], 0
    rows = {"single pair": (power[:-1], jobs), "all pairs": (power[:-1].sum(0)[None], jobs * (len(power) - 1)), "sum of pairs": (power[-1:], jobs)}
    for kind, (p, shape) in rows.items():
        for w in WIDTHS:
            c = np.cumsum(np.pad(p, ((0, 0), (1, 0))), axis=1)
            s = c[:, w:] - c[:, :-w]
            places += s.size
            g, k = np.unravel_index(s.argmax(), s.shape)
            found.append({"kind": kind, "width_hz": w * hertz, "frequency_hz": (k + 1 + (w - 1) / 2) * hertz, "pair": int(g) if kind == "single pair" else None,
                          "p_single": float(gamma.sf(s[g, k], shape * w))})
    return {"places": places, "best": min(found, key=lambda q: q["p_single"]), "all": found}


def delays(slot: np.ndarray, speaker: np.ndarray) -> np.ndarray:
    """Correlation [pair, delay] of the slot means with the settings ``delay`` slots earlier, variance 1 without a signal."""
    n = slot.shape[1]
    out = np.fft.irfft(np.fft.rfft(slot, axis=1) * np.conj(np.fft.rfft(speaker, axis=1)), n, axis=1)
    weight = np.fft.irfft(np.fft.rfft((slot != 0).astype(float), axis=1) * np.conj(np.fft.rfft(speaker ** 2, axis=1)), n, axis=1)
    return out / np.sqrt(np.maximum(weight, 1))


def echo(u: np.ndarray, cross: np.ndarray, strength: np.ndarray, slot_seconds: float) -> tuple[dict, dict]:
    """u [pair, delay]: mean over jobs x sqrt(jobs). cross [pair, frequency]: sum over jobs of spectrum of B x conjugate spectrum of A's settings, strength: sum of the squared spectra of the
    settings (a random order does not contain all frequencies equally). The variance is taken from the places themselves, because slots scatter a little more than coin tosses."""
    pairs, n = u.shape
    u = u / u.std(1, keepdims=True)
    e = [("single pair", u ** 2, 1), ("all pairs", (u ** 2).sum(0)[None], pairs), ("sum of pairs", (u.sum(0) ** 2 / pairs)[None], 1)]
    h = cross / np.sqrt(np.maximum(strength, 1e-9))
    h = h[:, 1:]                                                                             # the mean of every record was removed: nothing at frequency 0
    h /= np.sqrt((np.abs(h) ** 2).mean(1, keepdims=True))                                    # mean power 1
    dof = np.full(h.shape[1], 2)
    if n % 2 == 0:
        dof[-1] = 1
    power = np.abs(h) ** 2 * dof                                                             # chi-square with dof degrees
    total = np.abs(h.sum(0)) ** 2 / pairs * dof
    f = [("single pair", power, dof), ("all pairs", power.sum(0)[None], dof * pairs), ("sum of pairs", total[None], dof)]
    out = []
    for name, rows in (("delay_ms", e), ("frequency_hz", f)):
        found, places = [], 0
        for kind, value, d in rows:
            p = chi2.sf(value, d)
            places += p.size
            g, k = np.unravel_index(p.argmin(), p.shape)
            found.append({"kind": kind, name: float(k * slot_seconds * 1e3 if name == "delay_ms" else (k + 1) / n / slot_seconds), "pair": int(g) if kind == "single pair" else None, "p_single": float(p[g, k])})
        out.append({"places": places, "best": min(found, key=lambda q: q["p_single"]), "all": found})
    return out[0], out[1]


def search(jobs: list[tuple[np.ndarray, np.ndarray]], period: float, arm: str = "silent", sham: bool = False) -> dict:
    """jobs: (B's bits [slot, pair, round], order [slot, pair, (arm, i)])"""
    pairs, slots, rounds = jobs[0][0].shape[1], jobs[0][0].shape[0], jobs[0][0].shape[2]
    out, hertz = {}, 1 / (slots * rounds * period)
    ready = [prepare(r, o, arm) for r, o in jobs]
    for with_basis in (False, True):
        power, u, cross, strength = 0, np.zeros((pairs, slots)), 0, 0
        for j, (x, slot) in enumerate(ready):
            a, own = signs(jobs[(j + 1) % len(jobs)][1] if sham else jobs[j][1], with_basis)
            own = signs(jobs[j][1], with_basis)[1]                                               # B's own basis is always the real one
            if sham:
                a = np.where(a == 0, 1, a)                                                    # a foreign calibration slot has no setting
            power = power + spectra(x, a * own)
            u += delays(slot * own, a) / np.sqrt(len(jobs))
            spectrum = np.fft.rfft(a, axis=1)
            cross, strength = cross + np.fft.rfft(slot * own, axis=1) * np.conj(spectrum), strength + np.abs(spectrum) ** 2
        name = "with basis" if with_basis else "plain"
        out[f"tone {name}"] = tone(power, len(jobs), hertz)
        out[f"echo {name}"], out[f"filter {name}"] = echo(u, cross, strength, period)
    p = {}
    for kind in ("tone", "echo", "filter"):
        two = [out[f"{kind} {n}"] for n in ("plain", "with basis")]
        p[kind] = min(1.0, min(q["best"]["p_single"] for q in two) * sum(q["places"] for q in two))
    return {"p": min(1.0, 3 * min(p.values())), "p_by_search": p, "searches": out}


def own_lines(jobs, period: float, top: int = 8) -> list[dict]:
    """What B carries by itself, whatever is done to A (hum of the chip and its surroundings). Description, not a test of the question."""
    power = 0
    for r, o in jobs:
        x = r.transpose(1, 0, 2).astype(np.float32)
        x -= x.mean(-1, keepdims=True)
        x *= (o[..., 0] != ARMS.index("calibration")).T[..., None]
        power = power + spectra(x, np.ones(x.shape[:2], np.float32))
    n, slots = len(jobs), jobs[0][0].shape[0]
    hertz, both = 1 / (slots * jobs[0][0].shape[2] * period), power[:-1].sum(0)
    p = np.minimum(gamma.sf(both, n * (len(power) - 1)), gamma.sf(power[-1], n)) * 2 * len(both)
    return [{"frequency_hz": float((k + 1) * hertz), "p": float(min(1, p[k]))} for k in np.argsort(p)[:top]]


# ====================================================================== artificial records and commands
def artificial(rng, jobs: int, pairs: int, rounds: int, period: float, hertz: float = 0.0, delay: int | None = None, size: float = 0.0, entangled_only: bool = True) -> list:
    """Coin tosses; B follows a tone that depends on a, or repeats a after ``delay`` slots."""
    from .plan import PER_JOB

    cells = np.array([(ARMS.index(a), i) for a, n in PER_JOB.items() for i in range(4) for _ in range(n // 4)])
    out = []
    for _ in range(jobs):
        o = np.stack([cells[rng.permutation(len(cells))] for _ in range(pairs)], 1)
        a = signs(o, False)[0]
        hears = (o[..., 0] == ARMS.index("silent")).T if entangled_only else np.ones(a.shape, bool)
        q = np.full((pairs, len(cells), rounds), 0.5, np.float32)
        if hertz:
            t = (np.arange(rounds) * len(cells) + np.arange(len(cells))[:, None]) * period
            q += (size * np.cos(2 * np.pi * hertz * t + rng.uniform(0, 6.28))).astype(np.float32) * (a * hears)[..., None]
        if delay is not None:
            q += size * (np.roll(a, delay, axis=1) * hears)[..., None]
        out.append(((rng.random(q.shape, np.float32) >= q).transpose(1, 0, 2).astype(np.uint8), o))
    return out


TEXT = "Ни на одной частоте и ни с какой задержкой вторая частица действий с первой не слышит."
CANDIDATE = "Есть кандидат. Это ЕЩЁ НЕ находка: нужен новый запуск именно на этой частоте или задержке."


def place(q: dict) -> str:
    where = f"{q['frequency_hz']:.3f} Гц" if "frequency_hz" in q else f"задержка {q['delay_ms']:.2f} мс"
    return where + {"single pair": f", одна пара (№ {q['pair']})", "all pairs": ", все пары", "sum of pairs": ", сумма пар"}[q["kind"]]


def report(r: dict) -> str:
    main = r["silent"]
    L = [CANDIDATE if main["p"] < ALPHA else TEXT, "", f"Главный поиск (пары запутаны, первая частица не измеряется): p = {main['p']:.3g} с поправкой на все места поиска (порог {ALPHA})"]
    names = {"tone": "ритм любой частоты", "echo": "повтор с задержкой", "filter": "отклик по частотам"}
    for k, name in names.items():
        two = [main["searches"][f"{k} {n}"] for n in ("plain", "with basis")]
        best = min(two, key=lambda q: q["best"]["p_single"])["best"]
        L.append(f"  {name}: мест {sum(q['places'] for q in two)}, p = {main['p_by_search'][k]:.3g}; сильнее всего: {place(best)}")
    L += ["", "Контрольные поиски по тем же правилам:", f"  пары без запутанности: p = {r['product']['p']:.3g}", f"  настройки чужого задания: p = {r['sham']['p']:.3g}", "",
          "Собственные ритмы второй частицы, не зависящие от первой (описание, не проверка вопроса):"]
    lines = [q for q in r["own_lines"] if q["p"] < ALPHA]
    L += [f"  {q['frequency_hz']:.3f} Гц: p = {q['p']:.3g}" for q in lines] or ["  не найдены"]
    return "\n".join(L)


def run(name: str, out: Path) -> None:
    folder, plan = program.load(name)
    if out.exists():
        raise SystemExit("Отчёт уже есть и не перезаписывается.")
    sent = [r for r in json.loads((folder / "jobs.json").read_text()) if "period" in r]
    jobs = [(np.load(folder / f"runs_{r['job']}.npz")["runs"] >> 1, np.array(plan["order"][r["job"]]).transpose(1, 0, 2)) for r in sent]
    period = float(np.mean([r["period"] for r in sent]))
    r = {"jobs": len(jobs), "period": period, "silent": search(jobs, period), "product": search(jobs, period, "product"), "sham": search(jobs, period, sham=True), "own_lines": own_lines(jobs, period)}
    out.mkdir(parents=True)
    (out / "result.json").write_text(json.dumps(r, indent=1), encoding="utf-8", newline="\n")
    (out / "report.txt").write_text(report(r) + "\n", encoding="utf-8", newline="\n")
    print(report(r))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.name, a.out)
