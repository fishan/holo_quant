"""The tuner: search for an unknown signature on the open half of a record, lock on, read the sealed half.

Input: a record x [channel, sample], the block length, the schedule of the OPEN blocks. Output: one score per sealed block (larger: "on").
Never sees the sealed part of the schedule, the kind of the stream or its parameters.

    untuned   total power, no search                        tone      all frequencies x delays, then coherent demodulation; frequency and phase are
    code      all periods x delays, then the learned                  tracked on the sealed half without its schedule
              waveform; ``code_holo`` keeps only its phase   bands     power and cross-channel coherence in all bands x delays
              spectrum (HoloEngine's whitening)             vectron   AxisMix network on the features found by ``bands``; ``logistic``: same input
    auto      reads with the search (tone, code or bands) whose find is the least likely by chance, all tried settings counted
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy.ndimage import median_filter
from scipy.stats import norm, rankdata

from ..holographic.vectron import VectronHoloEngine

SEARCHES = ("tone", "code", "bands")
PAD = 4                                                                  # zero padding of the block spectra
METHODS = ("untuned", *SEARCHES, "code_holo", "logistic", "vectron", "auto")


def auc(score: np.ndarray, s: np.ndarray) -> float:
    r, m = rankdata(score), int((s > 0).sum())
    return float((r[s > 0].sum() - m * (m + 1) / 2) / (m * (len(s) - m)))


def flatten(x: np.ndarray, window: int = 1024) -> np.ndarray:
    """Divides out the smooth noise spectrum of every channel (uses no schedule); narrow lines stay."""
    x = x - x.mean(1, keepdims=True)
    seg = x[:, : x.shape[1] // window * window].reshape(len(x), -1, window)
    psd = median_filter((np.abs(np.fft.rfft(seg * np.hanning(window))) ** 2).mean(1), size=(1, 17), mode="nearest")
    f = np.fft.rfftfreq(x.shape[1])
    gain = np.array([1 / np.sqrt(np.interp(f, np.fft.rfftfreq(window), p)) for p in psd])
    y = np.fft.irfft(np.fft.rfft(x) * gain, x.shape[1])
    return y / y.std(1, keepdims=True)


def part(x, blocks: np.ndarray, length: int, lag: int) -> tuple[np.ndarray, np.ndarray]:
    """Samples [channel, block, sample] of consecutive blocks and their absolute times."""
    a, b = blocks[0] * length + lag, (blocks[-1] + 1) * length + lag
    return x[:, a:b].reshape(len(x), len(blocks), length), np.arange(a, b)


# ====================================================================== search
@lru_cache(maxsize=None)
def combs(low: int, high: int, size: int):
    """Spectrum bins of all harmonics of all periods low..high-1."""
    k = [np.rint(np.arange(0, p // 2 + 1) / p * size).astype(int) for p in range(low, high)]
    count = np.array([len(v) for v in k])
    return np.concatenate(k), np.concatenate([[0], np.cumsum(count)[:-1]]), count


def log_chance(total, terms, tried: int) -> float:
    """log10 of the probability that the largest of ``tried`` sums of ``terms`` unit exponentials is this large (Wilson-Hilferty, Bonferroni)."""
    k = 2 * terms
    z = ((2 * total / k) ** (1 / 3) - (1 - 2 / (9 * k))) / math.sqrt(2 / (9 * k))
    return float(min(0.0, norm.logsf(z) / math.log(10) + math.log10(tried)))


def search(x, s, blocks, length, c) -> dict:
    """Best (-log10 chance, delay, frequency) and (-log10 chance, delay, period): the spectrum of the record multiplied by the open schedule."""
    best = {"tone": (-np.inf,), "code": (-np.inf,)}
    for lag in range(0, length, length // c["lags"]):
        y, _ = part(x, blocks, length, lag)
        y = y - y.mean(1, keepdims=True)                                       # steady patterns; the schedule is balanced, so nothing else is lost
        spread = (np.abs(np.fft.rfft(y, PAD * length)) ** 2).mean(1) / length   # block power: a foreign line that comes and goes raises it
        y = (y * s[None, :, None]).reshape(len(x), -1)
        size = 2 * y.shape[1]
        near = np.rint(np.arange(size // 2 + 1) / size * PAD * length).astype(int)
        p = (np.abs(np.fft.rfft(y, size)) ** 2 / spread[:, near]).sum(0) / y.shape[1]
        k = int(np.argmax(p))
        best["tone"] = max(best["tone"], (-log_chance(p[k], len(x), len(p) * c["lags"]), lag, k / size))
        idx, start, count = combs(*c["period_range"], size)
        total = np.add.reduceat(p[idx], start)
        k = int(np.argmax((total / len(x) - count) / np.sqrt(count)))
        best["code"] = max(best["code"], (-log_chance(total[k], len(x) * count[k], len(count) * c["lags"]), lag, c["period_range"][0] + k))
    return best


# ====================================================================== lock and read
def demodulate(x, blocks, length, lag, f):
    y, t = part(x, blocks, length, lag)
    return (y * np.exp(-2j * np.pi * f * t).reshape(1, len(blocks), length)).sum(-1), t.reshape(len(blocks), length).mean(1)


def read_tone(x, s, train, test, length, lag, f) -> np.ndarray:
    z, t = demodulate(x, train, length, lag, f)
    u, v = demodulate(x, test, length, lag, f)
    background = z[:, s < 0].mean(1, keepdims=True)                            # a steady line at this frequency would spoil the phase
    z, u = z - background, u - background
    weight = np.conj((z * s).mean(1))
    a, b = weight @ z, weight @ u
    shift = np.linspace(-0.5, 0.5, 21) / (len(train) * length)                 # fine tuning; the sealed half helps without its schedule
    turn = lambda time: np.exp(-2j * np.pi * shift[:, None] * time[None])       # noqa: E731
    total = turn(t) @ (a * s) + turn(v) @ b
    k = int(np.argmax(np.abs(total)))
    return np.real(b * turn(v)[k] * np.exp(-1j * np.angle(total[k])))


def learn_code(x, s, train, length, lag, period) -> np.ndarray:
    y, t = part(x, train, length, lag)
    y = (y * s[None, :, None]).reshape(len(x), -1)
    return np.array([np.bincount(t % period, weights=v, minlength=period) for v in y]) / (len(t) / period)


def read_code(x, w, test, length, lag) -> np.ndarray:
    y, t = part(x, test, length, lag)
    return (y * w[:, t % w.shape[1]].reshape(len(x), len(test), length)).sum((0, 2)) / length


def features(x, blocks, length, lag) -> np.ndarray:
    """log power in fine and coarse bands, coherence of all channel pairs in coarse bands."""
    y, _ = part(x, blocks, length, lag)
    z = np.fft.rfft(y * np.hanning(length))[..., 1:]
    def pool(v, width):
        return v[..., : v.shape[-1] // width * width].reshape(*v.shape[:-1], -1, width).mean(-1)
    power = np.abs(z) ** 2
    coarse = pool(power, 16)
    i, j = np.triu_indices(len(x), 1)
    cross = pool(z[i] * np.conj(z[j]), 16) / np.sqrt(coarse[i] * coarse[j])
    out = [np.log(pool(power, 2)), np.log(coarse), cross.real, cross.imag]
    return np.concatenate([v.transpose(1, 0, 2).reshape(len(blocks), -1) for v in out], 1)


def find_bands(x, s, train, length, c) -> tuple:
    best = (-np.inf,)
    for lag in range(0, length, length // c["lags"]):
        f = features(x, train, length, lag)
        a, b = f[s > 0], f[s < 0]
        t = (a.mean(0) - b.mean(0)) / np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b))
        order = np.argsort(-np.abs(t))[: c["inputs"]]
        value = float((t[order[: c["bands"]]] ** 2).sum())
        if value > best[0]:
            best = value, lag, order, t[order], f[:, order].mean(0), f[:, order].std(0)
    return best


def read(x, s, train, test, length, c, methods, seed=0) -> dict:
    """Scores of the test blocks and the settings found; s is the schedule of the train blocks."""
    out, found = {}, {}
    if {"tone", "code", "code_holo"} & set(methods):
        best = search(x, s, train, length, c)
        found["tone"], found["code"] = best["tone"], best["code"]
        if "tone" in methods:
            out["tone"] = read_tone(x, s, train, test, length, *best["tone"][1:])
        w = learn_code(x, s, train, length, *best["code"][1:])
        if "code" in methods:
            out["code"] = read_code(x, w, test, length, best["code"][1])
        if "code_holo" in methods:
            out["code_holo"] = read_code(x, np.array([VectronHoloEngine.whiten(v) for v in w]), test, length, best["code"][1])
    if {"bands", "logistic", "vectron"} & set(methods):
        _, lag, order, t, mean, std = find_bands(x, s, train, length, c)
        n, tried = len(train), features(x, train[:1], length, 0).size * c["lags"]
        z = math.sqrt((n - 2.5) * math.log1p(t[0] ** 2 / (n - 2)))                                   # normal equivalent of the largest t
        found["bands"] = (-min(0.0, float(norm.logsf(z) + math.log(2 * tried)) / math.log(10)), lag, order[: c["bands"]].tolist())
        a, b = (((features(x, k, length, lag)[:, order] - mean) / std) for k in (train, test))
        if "bands" in methods:
            out["bands"] = b[:, : c["bands"]] @ t[: c["bands"]]
        if "logistic" in methods:
            from sklearn.linear_model import LogisticRegression

            out["logistic"] = LogisticRegression(C=0.03, max_iter=300).fit(a, s > 0).decision_function(b)
        if "vectron" in methods:
            from .axis_mix import fit_predict

            out["vectron"] = fit_predict(a, s, b, seed, c["network"])
    if "untuned" in methods:
        power = lambda k: (part(x, k, length, 0)[0] ** 2).mean((0, 2))          # noqa: E731
        p = power(train)
        out["untuned"] = power(test) * np.sign(p[s > 0].mean() - p[s < 0].mean())
    if "auto" in methods:
        found["auto"] = max(SEARCHES, key=lambda m: found[m][0])
        out["auto"] = out[found["auto"]]
    return out, found
