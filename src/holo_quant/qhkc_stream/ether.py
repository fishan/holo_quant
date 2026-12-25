"""The simulated ether: noise, foreign transmitters and one scheduled stream of unknown signature. No analysis code is imported.

A session is a record x [channel, sample] of N blocks of L samples (plus one block at the end for the delay) and a schedule of +1 (stream on) /
-1 (off), balanced in either half. Amplitudes are given relative to the noise of a channel (rms = 1).

    tone    a steady sinusoid                      drift   a sinusoid whose phase wanders (coherent for about a block)
    code    a repeating random waveform            link    noise in a band: shared by the channels when on, independent when off;
                                                           the power of every channel stays the same
    silence noise and foreign transmitters only    foreign the same with four times as many, stronger foreign transmitters

    entangled  outcomes of Bob's half of an entangled pair, Alice acts / does not act according to the schedule, NO link (category 1)
    coupled    the same with a weak physical exchange coupling between A and B (category 2)
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

STREAMS, CONTROLS, QUANTUM = ("tone", "drift", "code", "link"), ("silence", "foreign"), ("entangled", "coupled")


def schedule(rng, n: int) -> np.ndarray:
    return np.concatenate([rng.permutation(np.repeat([1, -1], n // 4)) for _ in range(2)])


def pink(rng, shape) -> np.ndarray:
    f = np.fft.rfftfreq(shape[-1])
    f[0] = f[1]
    x = np.fft.irfft(np.fft.rfft(rng.normal(size=shape)) / np.sqrt(f), shape[-1])
    return x / x.std(-1, keepdims=True)


def band_noise(rng, shape, low: float, high: float) -> np.ndarray:
    f = np.fft.rfftfreq(shape[-1])
    x = np.fft.irfft(np.fft.rfft(rng.normal(size=shape)) * ((f >= low) & (f < high)), shape[-1])
    return x / x.std(-1, keepdims=True)


def mixing(rng, channels: int) -> np.ndarray:
    m = rng.normal(size=channels)
    return m / np.sqrt(np.mean(m ** 2))


def waveform(rng, kind: str, channels: int, samples: int, c: dict) -> np.ndarray:
    """Stream of rms 1 (averaged over channels) as if it were always on."""
    t = np.arange(samples)
    if kind in ("tone", "drift"):
        phase = 2 * np.pi * rng.uniform(0.02, 0.45) * t + (np.cumsum(rng.normal(size=samples)) * np.sqrt(2 / c["block"]) if kind == "drift" else 0)
        return np.sqrt(2) * mixing(rng, channels)[:, None] * np.cos(phase[None] + rng.uniform(0, 2 * np.pi, (channels, 1)))
    period = int(rng.integers(*c["periods"]))
    w = rng.normal(size=period)
    w = (w - w.mean()) / w.std()
    return mixing(rng, channels)[:, None] * w[(t[None] + rng.integers(0, period, (channels, 1))) % period]


def switched(s: np.ndarray, length: int, delay: int, samples: int) -> np.ndarray:
    """1 while the stream is on; every block of the schedule acts from ``delay`` samples later."""
    on = np.zeros(samples)
    body = np.repeat(s > 0, length)[: samples - delay]
    on[delay: delay + len(body)] = body
    return on


def session(seed, kind: str, level: float, c: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    """(record, schedule, truth). ``truth`` holds what a receiver that knows the signature would use."""
    rng = np.random.default_rng(seed)
    n, length, channels = c["blocks"], c["block"], c["channels"]
    samples, s = (n + 1) * length, schedule(rng, n)
    if kind in QUANTUM:
        mean = laws(c["coupling"] if kind == "coupled" else 0.0)
        on = np.repeat(np.append(s, 1) > 0, length)
        slot = np.arange(samples) % mean.shape[1]
        return np.where(rng.random((3, samples)) < (1 + mean[on.astype(int), slot].T) / 2, 1.0, -1.0), s, {"delay": 0}
    x = np.sqrt(0.5) * rng.normal(size=(channels, samples)) + np.sqrt(0.5) * pink(rng, (channels, samples))
    strong = kind == "foreign"
    for _ in range(c["foreign"] * (4 if strong else 1)):
        other = int(rng.integers(length // 2, 2 * length))
        on = np.repeat(rng.random(samples // other + 1) < 0.5, other)[:samples]
        x += rng.uniform(0, c["foreign_level"] * (2 if strong else 1)) * on * waveform(rng, rng.choice(("tone", "drift", "code")), channels, samples, c)
    delay = int(rng.integers(0, length))
    truth = {"delay": delay}
    if kind in ("tone", "drift", "code"):
        u = waveform(rng, kind, channels, samples, c)
        x += level * switched(s, length, delay, samples) * u
        truth["waveform"] = u
    elif kind == "link":
        low = rng.uniform(0.03, 0.35)
        band, on = (low, low + c["link_width"]), switched(s, length, delay, samples)
        shared = mixing(rng, channels)[:, None]
        x += level * np.where(on > 0, np.sign(shared) * band_noise(rng, (1, samples), *band), band_noise(rng, (channels, samples), *band))
    return x, s, truth


@lru_cache(maxsize=None)
def laws(coupling: float) -> np.ndarray:
    """Bob's mean outcomes [Alice idle / acts, slot, axis] from qhkc_sim."""
    from ..qhkc_v3.stage_e_data import bob_bloch                              # physics side of stage E, imports no analysis

    p = {"slots": 16, "slot": 0.4, "alpha": np.pi / 8, "field_B": 0.8, "drive_A": 1.5, "T1": 20.0, "T2": 12.0}
    return np.array([bob_bloch(p, coupling, None), bob_bloch(p, coupling, "flip")])
