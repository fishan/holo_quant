"""Stage E, physics side: laws computed by qhkc_sim, samples, exact likelihood ratios, split export.

Imports no analysis code. Every data set is a two-class problem whose exact log-likelihood ratio is known, so the best AUC
any method can reach is known too. x has one row per series; entries are outcomes +-1.

    null      category 1  Bob's records, Alice acts / does not act, entangled pair, no link
    weak_*    category 2  the same with an exchange coupling J between A and B
    phase     category 2  Alice's drive has an unknown phase (new for every series); the class is drive on / off
    memory    one party   repeated weak measurements of Bob's qubit in one of two local fields: single outcomes and all averages are
                          identical, only temporal correlations differ
    pairs     category 1  JOINT records of A and B: Alice applies Z or nothing to her half of noisy Bell pairs (both measure X)
    triples   category 1  JOINT records of three parties: the same with noisy GHZ states; visible only in triple products

In ``pairs`` and ``triples`` the class is invisible to every single party; a method that finds it uses the compared records.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from ..qhkc_sim.dynamics import Hamiltonian, Lindbladian
from ..qhkc_sim.environment import thermal_relaxation
from ..qhkc_sim.evolution import Scenario, run as evolve
from ..qhkc_sim.export import make_package, write_split_package
from ..qhkc_sim.interaction import Protocol, exchange
from ..qhkc_sim.measurement import pauli_measurement, weak
from ..qhkc_sim.operators import X, Y, Z, pauli_vector
from ..qhkc_sim.sampling import stream
from ..qhkc_sim.space import Space
from ..qhkc_sim.state import DensityMatrix
from ..qhkc_sim.states import bell, partially_entangled


def auc(s1: np.ndarray, s0: np.ndarray) -> float:
    r = rankdata(np.concatenate([s1, s0]))
    return float((r[: len(s1)].sum() - len(s1) * (len(s1) + 1) / 2) / (len(s1) * len(s0)))


# ---------------------------------------------------------------------- laws
def bob_bloch(c: dict, j: float, action, alpha: float | None = None) -> np.ndarray:
    """Bob's Bloch vector [slot, axis]; action: None, "flip" or a drive phase."""
    times = [c["slot"] * (k + 1) for k in range(c["slots"])]
    ops, drive = [], []
    if action == "flip":
        ops = [(0.0, X, "A")]
    elif action is not None:
        drive = [(0.5 * c["drive_A"], math.cos(action) * X + math.sin(action) * Y, "A")]
    sc = Scenario(partially_entangled(c["alpha"] if alpha is None else alpha), [Protocol("A", ("A",), operations=ops, hamiltonian=drive), Protocol("B", ("B",))],
                  [(0.5 * c["field_B"], pauli_vector((1, 0, 1)), "B")],
                  thermal_relaxation("A", c["T1"], c["T2"]) + thermal_relaxation("B", c["T1"], c["T2"]), [exchange(j, "A", "B", "xy")] if j else [])
    states = evolve(sc, [0.0, *times]).states[1:]
    return np.array([[s.expectation(p, "B") for p in (X, Y, Z)] for s in states])


def bernoulli_task(r1: np.ndarray, r0: np.ndarray, weights: np.ndarray):
    """Independent outcomes with means r1[hypothesis, d] (mixture over hypotheses) against r0[d]."""
    def sample(y, rng):
        h = rng.choice(len(r1), size=y.size, p=weights)
        mean = np.where(y[:, None] == 1, r1[h], r0[None])
        return np.where(rng.random(mean.shape) < (1 + mean) / 2, 1, -1).astype(np.int8)

    def llr(x):
        up = (x > 0).astype(float)
        ll = lambda r: up @ np.log((1 + r) / 2).T + (1 - up) @ np.log((1 - r) / 2).T    # noqa: E731
        a = ll(r1) + np.log(weights)
        m = a.max(1)
        return m + np.log(np.exp(a - m[:, None]).sum(1)) - ll(r0[None])[:, 0]

    return sample, llr


def product_task(p1: np.ndarray, p0: np.ndarray, groups: int):
    """``groups`` independent blocks of k outcomes with laws p[o_1, ..., o_k] (index 0: outcome +1)."""
    k = p1.ndim

    def sample(y, rng):
        c1, c0 = np.cumsum(p1.ravel()), np.cumsum(p0.ravel())
        u = rng.random((y.size, groups))
        i = np.where(y[:, None] == 1, np.searchsorted(c1 / c1[-1], u, side="right"), np.searchsorted(c0 / c0[-1], u, side="right"))
        return (1 - 2 * np.stack(np.unravel_index(np.minimum(i, p1.size - 1), p1.shape), -1)).reshape(y.size, -1).astype(np.int8)

    def llr(x):
        o = ((1 - x.reshape(len(x), groups, k)) // 2).astype(int)
        return np.log(p1[tuple(o[..., i] for i in range(k))] / p0[tuple(o[..., i] for i in range(k))]).sum(1)

    return sample, llr


def monitored_task(c: dict):
    """Weak Z measurements of a driven, dephased qubit that starts in I/2; exact filter as sampler and likelihood."""
    space = Space([("B", 2)])
    kraus = [b.kraus[0] for b in weak("z", c["eta"]).branches]
    props = []
    for w in c["fields"]:
        lind = Lindbladian(Hamiltonian(space).add(0.5 * w, X, "B"), thermal_relaxation("B", 1e9, c["T2"]))
        props.append(lind.propagator(0.0, c["dt"]))

    def steps(rho, prop):
        rho = (rho.reshape(-1, 4) @ prop.T).reshape(-1, 2, 2)
        b = [k @ rho @ k.conj().T for k in kraus]
        return b, [np.einsum("nii->n", m).real for m in b]

    def sample(y, rng):
        rho = np.broadcast_to(np.eye(2, dtype=complex) / 2, (y.size, 2, 2)).copy()
        x = np.zeros((y.size, c["steps"]), np.int8)
        for i in range(c["steps"]):
            u = rng.random(y.size)
            for cls in (0, 1):
                m = y == cls
                b, p = steps(rho[m], props[cls])
                plus = u[m] < p[0] / (p[0] + p[1])
                x[m, i] = np.where(plus, 1, -1)
                rho[m] = np.where(plus[:, None, None], b[0] / p[0][:, None, None], b[1] / p[1][:, None, None])
        return x

    def loglik(x, prop):
        rho = np.broadcast_to(np.eye(2, dtype=complex) / 2, (len(x), 2, 2)).copy()
        out = np.zeros(len(x))
        for i in range(x.shape[1]):
            b, p = steps(rho, prop)
            plus = x[:, i] > 0
            q = np.where(plus, p[0], p[1])
            out += np.log(q)
            rho = np.where(plus[:, None, None], b[0], b[1]) / q[:, None, None]
        return out

    return sample, lambda x: loglik(x, props[1]) - loglik(x, props[0])


def ghz_law(v: float, flip: bool) -> np.ndarray:
    psi = np.zeros(8, complex)
    psi[0], psi[7] = 1 / math.sqrt(2), (-1 if flip else 1) / math.sqrt(2)
    return outcome_law(DensityMatrix(v * np.outer(psi, psi.conj()) + (1 - v) * np.eye(8) / 8, Space([(n, 2) for n in "ABC"])))


def outcome_law(rho: DensityMatrix) -> np.ndarray:
    e, n = pauli_measurement("x").effects(), len(rho.space.names)
    p = np.zeros((2,) * n)
    for idx in np.ndindex(*p.shape):
        m = np.eye(1)
        for i in idx:
            m = np.kron(m, e[i])
        p[idx] = np.trace(m @ rho.matrix).real
    return p


def tasks(c: dict) -> dict:
    """name -> (sampler, llr, category, who holds the records, dimension, fingerprint arrays)."""
    out, s = {}, c["series"]
    bernoulli = lambda r1, r0, w: (*bernoulli_task(r1, r0, w), [r1, r0])                 # noqa: E731
    flat = lambda j, a, al=None: bob_bloch(s, j, a, al).ravel()                                    # noqa: E731
    out["null"] = (*bernoulli(flat(0.0, "flip")[None], flat(0.0, None), np.ones(1)), 1, "Bob", 3 * s["slots"])
    for name, j in c["weak"].items():
        out[name] = (*bernoulli(flat(j, "flip")[None], flat(j, None), np.ones(1)), 2, "Bob", 3 * s["slots"])
    ph = c["phase"]
    n = ph["phases"]
    grid = np.stack([flat(ph["J"], 2 * math.pi * k / n, ph["alpha"]) for k in range(n)])
    out["phase"] = (*bernoulli(grid, flat(ph["J"], None, ph["alpha"]), np.full(n, 1 / n)), 2, "Bob", 3 * s["slots"])
    out["memory"] = (*monitored_task(c["memory"]), [np.array(c["memory"]["fields"])], 0, "Bob (no Alice)", c["memory"]["steps"])
    v, g = c["pairs"]["visibility"], c["pairs"]["groups"]
    noise = lambda k: DensityMatrix(v * bell(k).matrix + (1 - v) * np.eye(4) / 4, Space.qubits("A", "B"))        # noqa: E731
    p1, p0 = outcome_law(noise("phi_minus")), outcome_law(noise("phi_plus"))             # Z on A turns phi+ into phi-
    out["pairs"] = (*product_task(p1, p0, g), [p1, p0], 1, "Alice and Bob together", 2 * g)
    v, g = c["triples"]["visibility"], c["triples"]["groups"]
    p1, p0 = ghz_law(v, True), ghz_law(v, False)
    out["triples"] = (*product_task(p1, p0, g), [p1, p0], 1, "three parties together", 3 * g)
    return out


# ---------------------------------------------------------------------- export
def export(c: dict, seed: int, root: Path) -> dict:
    """Public package: x of all splits. Hidden packages: labels for training / validation, and (apart) labels and exact LLR of the test."""
    info = {}
    for name, (sample, llr, _, category, holder, d) in tasks(c).items():
        pub, tr, te = {}, {}, {}
        for split, n in (("train", c["n_train"][-1]), ("val", c["n_train"][-1] // 4), ("test", c["n_test"])):
            y = stream(seed, name, split, "labels").permutation(np.arange(n) % 2)
            x = sample(y, stream(seed, name, split, "records"))
            pub[f"series/{split}"] = x
            (te if split == "test" else tr)[f"truth/{split}"] = y.astype(np.int8)
        te["truth/llr"] = llr(pub["series/test"])
        meta = {"task": name, "records_held_by": holder, "columns": d, "values": "+1 / -1"}
        a, b = write_split_package(make_package({**pub, **tr}, meta, {"category": category}), root / "public" / name, root / "labels" / name)
        t, _ = write_split_package(make_package({**te, "series/none": np.zeros(1)}, {"task": name}, {}), root / "test_stub" / name, root / "test" / name)
        t.unlink()
        t.with_suffix(".json").unlink()
        info[name] = {"category": category, "holder": holder, "d": d}
    return info


def fingerprint(c: dict) -> str:
    """SHA-256 of the exact laws (recomputed after the analysis: it cannot have changed the physics)."""
    import hashlib

    h = hashlib.sha256()
    for name, t in tasks(c).items():
        h.update(name.encode())
        for a in t[2]:
            h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()
