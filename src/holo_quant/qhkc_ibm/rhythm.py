"""Tuned listening: does B's record carry a rhythm near a given frequency that depends on what is done to A?

Time of a run, established by order.py on the device: the circuits take turns, one run of each, then the next round. Run n of circuit k is executed at
(n x number of circuits + k) x period, the period follows from IBM's own time of the job. A job is therefore one record of about 40 s.
(This replaced a wrong assumption, "one circuit after another", after the first job and before anything about A and B had been looked at.)

The Schumann resonance is broad and wanders, so a band of +- 0.5 Hz is searched. In each job B's record is multiplied by +1 / -1 for the setting a, which leaves only
rhythms that depend on a. Three statistics per band:

    each       mean power over jobs, pairs and frequencies of the band (every pair may follow with its own sign and phase)
    together   the same for the sum of all pairs (one rhythm for the whole chip)
    line       strongest single frequency of the band, all pairs together, mean over jobs (a steady tone)

Reference: a is reshuffled within job, pair and basis of B, which keeps every rhythm of the chip itself. The largest standardised statistic of the set of bands gives one p-value.
"""
from __future__ import annotations

import numpy as np

from .plan import ALPHA, ARMS

SCHUMANN = (7.83, 14.3, 20.8, 27.3, 33.8)                                                 # Hz
COMPARISON = (11.0, 17.5, 24.0, 30.5, 37.0)                                               # Hz, between and above them
HALF_WIDTH = 0.5                                                                          # Hz
STEPS = 41                                                                                # frequencies in a band, 0.025 Hz apart = resolution of 40 s
NOMINAL_PERIOD = 111.7e-6                                                                 # s, for the simulator only
KINDS = ("each", "together", "line")


def grid(centres=SCHUMANN + COMPARISON) -> np.ndarray:
    return (np.array(centres)[:, None] + np.linspace(-HALF_WIDTH, HALF_WIDTH, STEPS)).ravel()


def amplitudes(bits: np.ndarray, period: float) -> np.ndarray:
    """Complex amplitudes [circuit, pair, frequency] of B's bits [circuit, pair, run] of one job; mean removed, mean power 1 for coin tosses."""
    circuits, pairs, n = bits.shape
    f = grid()
    x = bits.astype(np.float32)
    x -= x.mean(-1, keepdims=True)
    x /= np.maximum(x.std(-1, keepdims=True), 1e-6) * np.sqrt(n)
    phase = 2 * np.pi * f * np.arange(n)[:, None] * circuits * period
    flat = x.reshape(-1, n)
    z = (flat @ np.cos(phase).astype(np.float32) - 1j * (flat @ np.sin(phase).astype(np.float32))).reshape(circuits, pairs, -1)
    return (z * np.exp(-2j * np.pi * f * np.arange(circuits)[:, None, None] * period)).astype(np.complex64)


def listen(z: np.ndarray, order: np.ndarray, arm: str, pairs: list[int], draws: int = 1000, seed: int = 0) -> dict:
    """z [job, circuit, pair, frequency] with whole bands, order [job, circuit, pair, (arm, i)]; p-value for the whole set of bands."""
    rng, bands = np.random.default_rng(seed), z.shape[-1] // STEPS
    each, together, size = np.zeros((draws + 1, z.shape[-1])), np.zeros((draws + 1, z.shape[-1])), len(z) * len(pairs)
    for j in range(len(z)):
        total = 0
        for g in pairs:
            k = np.nonzero(order[j, :, g, 0] == ARMS.index(arm))[0]
            i = order[j, k, g, 1]
            k = k[np.argsort(i // 2, kind="stable")]                                       # both bases of B, equal in number
            s = np.tile((2.0 * (order[j, k, g, 1] % 2) - 1).reshape(2, -1), (draws + 1, 1, 1))
            s[1:] = rng.permuted(s[1:], axis=-1)                                           # row 0: the real settings
            s = (s.reshape(draws + 1, -1) / np.sqrt(len(k))).astype(np.float32)
            part = z[j, k, g]
            part = s @ part.real + 1j * (s @ part.imag)
            each += np.abs(part) ** 2 / size
            total = total + part
        together += np.abs(total) ** 2 / size
    each, together = (x.reshape(draws + 1, bands, STEPS) for x in (each, together))
    every = np.stack([each.mean(-1), together.mean(-1), together.max(-1)], 1)               # [draw, kind, band]
    excess = every - every[1:].mean(0)
    score = excess / every[1:].std(0)
    reference = score[1:].max((1, 2))
    best = together[0].reshape(bands, STEPS).argmax(-1)
    return {"p": float((1 + (reference >= score[0].max()).sum()) / (1 + draws)), "score": dict(zip(KINDS, score[0].tolist())), "excess": dict(zip(KINDS, excess[0].tolist())),
            "line_offset_hz": np.linspace(-HALF_WIDTH, HALF_WIDTH, STEPS)[best].tolist()}


def analyse(plan: dict, z: np.ndarray, jobs: list[int], pairs: list[int], draws: int = 1000) -> dict:
    """z: amplitudes in the bands SCHUMANN + COMPARISON; pairs: those counted as entangled."""
    if not pairs or not jobs:
        return {}
    order, n = np.array([plan["order"][j] for j in jobs]).transpose(0, 2, 1, 3), len(SCHUMANN) * STEPS
    out = {f"{arm} {name}": listen(z[..., part], order, arm, pairs, draws) for arm in ("silent", "product") for name, part in (("schumann", slice(0, n)), ("comparison", slice(n, None)))}
    heard = {k: v["p"] < ALPHA for k, v in out.items()}
    own, other = out["silent schumann"], out["silent comparison"]
    kind = max(KINDS, key=lambda x: max(own["score"][x]))
    outside = heard["silent comparison"] and max(other["excess"][kind]) >= max(own["excess"][kind]) / 2
    out["verdict"] = "nothing" if not heard["silent schumann"] else "chip" if heard["product schumann"] else "any" if outside else "schumann"
    return out


TEXT = {"nothing": "На частотах Шумана вторая частица действий с первой не слышит.",
        "chip": "Ритм на частотах Шумана зависит от действий с первой частицей, но и без запутанности тоже. Это связь внутри чипа.",
        "any": "Ритм зависит от действий с первой частицей, но на посторонних частотах тоже. Частоты Шумана ничем не выделены.",
        "schumann": "Ритм на частотах Шумана зависит от действий с первой частицей; без запутанности этого не видно, на посторонних частотах нет или намного слабее. ЕЩЁ НЕ открытие: повторить с новым планом."}


def report(r: dict) -> str:
    if not r:
        return ""
    L = ["", f"Настройка на частоту (резонанс Шумана, полосы ±{HALF_WIDTH:g} Гц):", f"  {TEXT[r['verdict']]}"]
    for arm, a in (("silent", "связь есть"), ("product", "связи нет")):
        for name, f in (("schumann", SCHUMANN), ("comparison", COMPARISON)):
            q = r[f"{arm} {name}"]
            top = np.max([q["score"][k] for k in KINDS], axis=0)
            L.append(f"  {a}, {'частоты Шумана' if name == 'schumann' else 'посторонние частоты'}: p = {q['p']:.3g} (порог {ALPHA}); отклонение в сигмах: "
                     + ", ".join(f"{x:g} Гц {u:.1f}" for x, u in zip(f, top)))
    return "\n".join(L)
