"""Tuned listening: does B's record carry a rhythm of a given frequency that depends on what is done to A?

Runs follow one another every rep_delay + circuit length, so one circuit is a record of B in time (0.24 s with the default plan: 4 Hz resolution).
Pauses between circuits are not known, therefore every circuit has its own phase. Two statistics per frequency:

    power      mean power of the circuits with a = 1 minus a = 0 (the rhythm appears or grows for one of the settings)
    together   power of sum over pairs of (+1 / -1 for a) x amplitude (one rhythm for the whole chip, its sign follows a)

The reference distribution is the plan's own randomisation: a is reshuffled within job, pair and basis of B, which keeps every rhythm of the chip itself (mains, drifts).
The largest standardised statistic of the set of frequencies gives one p-value, so looking at five frequencies is paid for.
"""
from __future__ import annotations

import numpy as np

from .plan import ALPHA, ARMS

SCHUMANN = (7.83, 14.3, 20.8, 27.3, 33.8)                                                 # Hz
COMPARISON = (11.0, 17.5, 24.0, 30.5, 37.0)                                               # Hz, between and above them
LENGTH = 4e-6                                                                             # s, gates and reading


def amplitudes(bits: np.ndarray, period: float, frequencies=SCHUMANN + COMPARISON) -> np.ndarray:
    """Complex amplitude [..., frequency] of B's bits [..., run], constant removed, unit variance for coin tosses."""
    n = bits.shape[-1]
    t, out = np.arange(n) * period, []
    x = bits.reshape(-1, n).astype(np.float32)
    x -= x.mean(1, keepdims=True)
    for f in frequencies:
        w = np.stack([np.cos(2 * np.pi * f * t), np.sin(2 * np.pi * f * t)], 1)
        w = np.linalg.qr(w - w.mean(0))[0].astype(np.float32)
        z = x @ w
        out.append(z[:, 0] + 1j * z[:, 1])
    spread = x.std(1)
    return (np.stack(out, -1) / np.where(spread > 0, spread, 1)[:, None] / np.sqrt(2)).reshape(*bits.shape[:-1], len(frequencies))


def statistics(z, power, s, use):
    """z [job, circuit, pair, frequency], s = +1 / -1 on the used cells, 0 elsewhere."""
    n = use.sum(2)
    together = np.abs(np.einsum("jkgf,jkg->jkf", z, s)) ** 2 / np.maximum(n, 1)[..., None]
    return np.concatenate([np.einsum("jkgf,jkg->f", power, s) / use.sum() * 2, together.sum((0, 1)) / (n > 0).sum()])


def listen(z: np.ndarray, order: np.ndarray, arm: str, pairs: list[int], draws: int = 1000, seed: int = 0) -> dict:
    """order [job, circuit, pair, (arm, i)]; p-value for the whole set of frequencies in z."""
    z, order, rng = z[:, :, pairs].astype(np.complex64), order[:, :, pairs], np.random.default_rng(seed)
    use, i = order[..., 0] == ARMS.index(arm), order[..., 1]
    s = np.where(use, 2.0 * (i % 2) - 1, 0).astype(np.float32)
    # used cells sorted by job, pair, basis: equal blocks to shuffle within
    j, k, g = np.nonzero(use)
    rank = np.lexsort((k, i[j, k, g] // 2, g, j))
    j, k, g = j[rank], k[rank], g[rank]
    block = np.bincount(np.unique(np.stack([j, g, i[j, k, g] // 2], 1), axis=0, return_inverse=True)[1].ravel())
    assert np.all(block == block[0])
    blocks, power = s[j, k, g].reshape(-1, block[0]), np.abs(z) ** 2
    real, null = statistics(z, power, s, use), []
    for _ in range(draws):
        t = np.zeros_like(s)
        t[j, k, g] = rng.permuted(blocks, axis=1).ravel()
        null.append(statistics(z, power, t, use))
    null = np.array(null)
    mean, sd, half = null.mean(0), null.std(0), len(real) // 2
    score, reference = (real - mean) / sd, (null - mean) / sd
    score[:half], reference[:, :half] = np.abs(score[:half]), np.abs(reference[:, :half])      # the power may grow for either setting
    return {"p": float((1 + (reference.max(1) >= score.max()).sum()) / (1 + draws)), "power": score[:half].tolist(), "together": score[half:].tolist(),
            "excess": [np.abs((real - mean)[:half]).tolist(), (real - mean)[half:].tolist()]}


def analyse(plan: dict, z: np.ndarray, jobs: list[int], pairs: list[int]) -> dict:
    """z: amplitudes at SCHUMANN + COMPARISON; pairs: those counted as entangled."""
    if not pairs:
        return {}
    order, n = np.array([plan["order"][j] for j in jobs]).transpose(0, 2, 1, 3), len(SCHUMANN)
    out = {f"{arm} {name}": listen(z[..., part], order, arm, pairs) for arm in ("silent", "product") for name, part in (("schumann", slice(0, n)), ("comparison", slice(n, None)))}
    heard = {k: v["p"] < ALPHA for k, v in out.items()}
    own, other = out["silent schumann"], out["silent comparison"]
    kind = 0 if max(own["power"]) >= max(own["together"]) else 1                              # a strong rhythm leaks to its neighbours with about 1/5 of its power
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
    L = ["", "Настройка на частоту (резонанс Шумана):", f"  {TEXT[r['verdict']]}"]
    for arm, a in (("silent", "связь есть"), ("product", "связи нет")):
        for name, f in (("schumann", SCHUMANN), ("comparison", COMPARISON)):
            q = r[f"{arm} {name}"]
            L.append(f"  {a}, {'частоты Шумана' if name == 'schumann' else 'посторонние частоты'}: p = {q['p']:.3g} (порог {ALPHA}); отклонение в сигмах: "
                     + ", ".join(f"{x:g} Гц {max(u, v):.1f}" for x, u, v in zip(f, q["power"], q["together"])))
    return "\n".join(L)
