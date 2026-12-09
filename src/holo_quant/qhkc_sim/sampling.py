"""Monte Carlo from exact outcome laws: finite-sample records and their consistency with the law.

The exact law of every outcome history comes from a model's outcome tree. Sampling draws whole
histories (all parties' outcomes jointly) by inverse CDF with uniforms from a caller-supplied
generator, so a party's records are a marginal of a correct joint sample -- nothing is sampled
"from Bob's side only" by construction.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy import stats as _st

from .evolution import Branch


def joint_law(branches: Sequence[Branch], parties: Sequence[str]) -> tuple[list[tuple], np.ndarray]:
    """(records, probabilities): record = tuple of per-party outcome tuples, in ``parties`` order."""
    acc: dict[tuple, float] = {}
    for b in branches:
        key = tuple(tuple(o[3] for o in b.outcomes if o[1] == p) for p in parties)
        acc[key] = acc.get(key, 0.0) + b.probability
    keys = sorted(acc)
    p = np.array([acc[k] for k in keys])
    return keys, p / p.sum()


def draw(p: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Inverse CDF: indices for uniforms u (vectorised)."""
    c = np.cumsum(p)
    c[-1] = 1.0
    return np.minimum(np.searchsorted(c, u, side="right"), len(p) - 1)


def sample(p: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    return draw(np.asarray(p, dtype=float), rng.random(int(n)))


def chi2_gof(counts: np.ndarray, p: np.ndarray, min_expected: float = 5.0) -> dict:
    """Pearson goodness of fit of counts to the exact law; cells with tiny expectation are pooled."""
    counts, p = np.asarray(counts, dtype=float), np.asarray(p, dtype=float)
    n = counts.sum()
    exp = n * p
    big = exp >= min_expected
    obs_c, exp_c = list(counts[big]), list(exp[big])
    if (~big).any() and exp[~big].sum() > 0:
        obs_c.append(counts[~big].sum())
        exp_c.append(exp[~big].sum())
    if len(obs_c) < 2:
        return {"chi2": 0.0, "dof": 0, "p": 1.0, "n": int(n)}
    chi2 = float(np.sum((np.array(obs_c) - np.array(exp_c)) ** 2 / np.array(exp_c)))
    dof = len(obs_c) - 1
    return {"chi2": chi2, "dof": dof, "p": float(_st.chi2.sf(chi2, dof)), "n": int(n)}


def stream(seed: int, *names) -> np.random.Generator:
    """Independent generator for (seed, names): PCG64 seeded by a SeedSequence with a name-derived
    spawn key (stable across runs and platforms)."""
    import zlib

    key = tuple(zlib.crc32(str(n).encode("utf-8")) for n in names)
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(int(seed), spawn_key=key)))
