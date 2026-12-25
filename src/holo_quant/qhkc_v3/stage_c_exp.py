"""Stage C, experimental part of the v3 validation: published records against qhkc_sim.

    PYTHONPATH=src python -m holo_quant.qhkc_v3.stage_c_exp --config configs/qhkc_sim_v3_stage_c_exp.json --out DIR

Three data sets (datasets/external_qhkc/README.md):
  bell   two spin-spin Bell tests over 1.3 km: outcome law predicted from separately published parameters (no
         fit), test of no-signalling on the records themselves;
  tomo   two-slot process tomography of superconducting qubits (Bob's side alone: memory, not signalling):
         physical models fitted on one half of the circuits and scored on the other half;
  ucsb   preparation of an entangled state by a PHYSICAL exchange coupling, predicted from published T1, T2*, S/h.
"""
from __future__ import annotations

from . import check_seed, common                       # common first: limits BLAS threads

import math
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares
from scipy.stats import binom, fisher_exact

from ..qhkc_sim import correlations as cr
from ..qhkc_sim.channels import Channel
from ..qhkc_sim.dynamics import generator_matrix
from ..qhkc_sim.environment import thermal_relaxation
from ..qhkc_sim.evolution import Scenario, run as evolve
from ..qhkc_sim.interaction import Protocol, Pulse, exchange
from ..qhkc_sim.measurement import povm
from ..qhkc_sim.operators import I2, SIGMA_MINUS, X, Y, Z, pauli_vector
from ..qhkc_sim.space import Space
from ..qhkc_sim.state import DensityMatrix
from ..qhkc_sim.states import basis_state
from . import exp_data

SIGMA = (X, Y, Z, I2)


# ====================================================================== Bell tests
def pair_state(f: float, z: float, psi: int) -> DensityMatrix:
    """Bell-diagonal state of fidelity f to psi-/psi+ with <ZZ> = -z and equal transverse correlations."""
    x = (4 * f - 1 - z) / 2
    m = (np.eye(4) - z * np.kron(Z, Z) + psi * x * (np.kron(X, X) + np.kron(Y, Y))) / 4
    return DensityMatrix(m, Space.qubits("A", "B"))


def bell_law(state: DensityMatrix, ro, eps: float) -> np.ndarray:
    """P[a, b, x, y] for the published measurement angles and mean readout fidelities."""
    ang = {"A": (0.0, math.pi / 2), "B": (-3 * math.pi / 4 - eps, 3 * math.pi / 4 + eps)}

    def meter(party, s):
        n = pauli_vector((math.sin(ang[party][s]), 0.0, math.cos(ang[party][s])))
        e = (I2 + (2 * ro[party] - 1) * n) / 2
        return povm([e, I2 - e])

    return np.array([[cr.joint_distribution(state, meter("A", a), "A", meter("B", b), "B") for b in (0, 1)] for a in (0, 1)])


def chsh(p: np.ndarray, psi: int) -> float:
    e = np.einsum("abxy,x,y->ab", p, [1, -1], [1, -1])
    return float(e[0, 0] + e[0, 1] + (e[1, 0] - e[1, 1]) * (-psi))


def g_stat(n: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Multinomial deviance given the settings; n[..., a, b, x, y]."""
    e = n.sum((-1, -2), keepdims=True) * p
    with np.errstate(divide="ignore", invalid="ignore"):
        return 2 * np.where(n > 0, n * np.log(n / e), 0.0).sum((-1, -2, -3, -4))


def g_test(n: np.ndarray, p: np.ndarray, rng, reps: int) -> dict:
    sim = np.stack([np.stack([rng.multinomial(n[a, b].sum(), p[a, b].ravel() / p[a, b].sum(), size=reps).reshape(reps, 2, 2)
                              for b in (0, 1)], 1) for a in (0, 1)], 1)
    g = float(g_stat(n, p))
    return {"G": g, "p": float((1 + np.sum(g_stat(sim, p) >= g)) / (reps + 1))}


def s_estimate(n: np.ndarray, psi: int) -> tuple[float, float]:
    tot = n.sum((2, 3))
    e = np.einsum("abxy,x,y->ab", n, [1, -1], [1, -1]) / tot
    return chsh(n / tot[..., None, None], psi), float(np.sqrt(np.sum((1 - e ** 2) / tot)))


def signalling(n: np.ndarray) -> list[dict]:
    """Does the far setting change the near outcome? Exact 2x2 tests and the difference of the +1 frequencies."""
    out = []
    for who, t in (("B given a", n.sum(2).transpose(1, 0, 2)), ("A given b", n.sum(3))):
        for own in (0, 1):
            k, m = t[own][:, 0], t[own].sum(1)
            f = k / m
            out.append({"who": who, "own_setting": own, "n": int(m.sum()), "difference": float(f[1] - f[0]),
                        "sigma": float(np.sqrt(np.sum(f * (1 - f) / m))), "p": float(fisher_exact(t[own])[1])})
    return out


def pooled(tests: list[dict], who: str) -> dict:
    w = np.array([1 / t["sigma"] ** 2 for t in tests if t["who"] == who])
    d = np.array([abs(t["difference"]) for t in tests if t["who"] == who])
    s = np.array([t["difference"] for t in tests if t["who"] == who])
    return {"largest": float(d.max()), "mean": float((w * s).sum() / w.sum()), "sigma": float(w.sum() ** -0.5)}


def bell_study(cfg: dict) -> dict:
    c = cfg["bell"]
    rng = np.random.default_rng(check_seed(cfg["seeds"]["bell"]))
    sets, res = {}, {}
    for run, names in c["files"].items():
        r = exp_data.delft(cfg["data"] + "/delft", names, cfg["sha256"])
        for psi in (-1, 1):
            m = (r["valid"] == 1) & (r["psi"] == psi)
            if m.any():
                sets[run, psi] = exp_data.bell_table(r, m)
        res[run] = {"recorded": len(r["a"]), "all_events": exp_data.bell_table(r, np.ones(len(r["a"]), bool))}
    f, zmin = c["fidelity"], (4 * c["fidelity"] - 1) / 3
    laws = lambda psi, f=f: {"isotropic": bell_law(pair_state(f, (4 * f - 1) / 3, psi), c["readout"], c["epsilon"]),       # noqa: E731
                             "zz_maximal": bell_law(pair_state(f, 1.0, psi), c["readout"], c["epsilon"])}
    dephased = {psi: bell_law(DensityMatrix(np.diag(np.diag(pair_state(f, zmin, psi).matrix)), Space.qubits("A", "B")),
                              c["readout"], c["epsilon"]) for psi in (-1, 1)}
    tables = {}
    for (run, psi), n in sets.items():
        s, ds = s_estimate(n, psi)
        k = int(sum(n[a, b, x, y] for a in (0, 1) for b in (0, 1) for x in (0, 1) for y in (0, 1)
                    if (x ^ y) == (a & (b if psi == -1 else 1 - b))))
        tables[f"{run} psi{'+' if psi > 0 else '-'}"] = {
            "run": run, "psi": psi, "counts": n.tolist(), "n": int(n.sum()), "k": k, "S": s, "dS": ds,
            "models": {name: {"S": chsh(p, psi), **g_test(n, p, rng, c["reps"])} for name, p in laws(psi).items()},
            "S_at_fidelity_limits": [chsh(laws(psi, f + d)["isotropic"], psi) for d in (-c["fidelity_error"], c["fidelity_error"])],
            "dephased": {"S": chsh(dephased[psi], psi), **g_test(n, dephased[psi], rng, c["reps"])},
            "signalling": signalling(n)}
    for run in res:
        t = [x for x in tables.values() if x["run"] == run]
        n, k, w = sum(x["n"] for x in t), sum(x["k"] for x in t), np.array([x["n"] for x in t]) / sum(x["n"] for x in t)
        xi = 0.75 + 3 * (c["tau"] + c["tau"] ** 2)
        res[run].update(n=n, k=k, S=float(w @ [x["S"] for x in t]), dS=float(np.sqrt(w ** 2 @ [x["dS"] ** 2 for x in t])),
                        p=float(binom.sf(k - 1, n, xi)), signalling=signalling(res[run]["all_events"]))
        res[run]["pooled_bounds"] = {who: pooled(res[run]["signalling"], who) for who in ("B given a", "A given b")}
        res[run]["all_events"] = res[run]["all_events"].tolist()
    minus = [k for k, x in tables.items() if x["psi"] == -1]
    both = sum(np.array(tables[k]["counts"]) for k in minus)
    joint = {"psi- of both runs": {**{name: g_test(both, p, rng, c["reps"]) for name, p in laws(-1).items()},
                                   "dephased": g_test(both, dephased[-1], rng, c["reps"])}}
    ps = [t["p"] for x in tables.values() for t in x["signalling"]] + [t["p"] for r in res.values() for t in r["signalling"]]
    pub = c["published"]
    ok = {"X1": all(res[r]["n"] == q["n"] and res[r]["k"] == q["k"] and round(res[r]["S"], 2) == q["S"] and round(res[r]["dS"], 2) == q["dS"]
                    and round(res[r]["p"], 3) == q["p"] for r, q in pub.items()),
          "X2": all(tables[k]["models"][m]["p"] > 0.01 for k in minus for m in ("isotropic", "zz_maximal"))
          and joint["psi- of both runs"]["dephased"]["p"] < 1e-3,
          "X3": min(ps) * len(ps) > 0.01}
    return {"runs": res, "sets": tables, "joint": joint, "smallest_p_times_tests": min(ps) * len(ps), "signalling_tests": len(ps), "ok": ok}


# ====================================================================== process matrices
_CP = np.array([[1, -1, 0, 0, 0, 0], [0, 0, 1, -1, 0, 0], [0, 0, 0, 0, 1, -1], [0, 0, 0, 0, 1, 1]], float)
_BASIS, _SIGN = (0, 1, 2, 2), np.array([[1, -1]] * 3 + [[1, 1]], float)


def process_matrix(p: np.ndarray) -> np.ndarray:
    """Linear inversion of P(label): W on A_O B_I B_O C_I, trace 4 (Giarmatzi et al., arXiv:2308.00750)."""
    q = p[:, _BASIS][:, :, :, _BASIS]                                                # i b k d o o'
    v = np.einsum("ai,ibkdxy,ck,bx,dy->abcd", _CP, q, _CP, _SIGN, _SIGN, optimize=True)
    w = np.zeros((16, 16), complex)
    for idx in np.ndindex(4, 4, 4, 4):
        a, b, c, d = (SIGMA[i] for i in idx)
        w += v[idx] / 16 * np.kron(np.kron(a.T, b), np.kron(c.T, d))
    return w


_B2 = np.array([[1, 0, 0, 1], [0, 1, 1, 0], [0, -1j, 1j, 0], [1, 0, 0, -1]]) / math.sqrt(2)      # rows: I, X, Y, Z (vectorised)
_P4 = np.einsum("aij,bkl,cmn,dop->abcdikmojlnp", *[_B2.reshape(4, 2, 2)] * 4).reshape(256, 256)
_FREE = np.ones((4, 4, 4, 4), bool)
_FREE[:, :, 1:, 0] = False                                  # nothing before C depends on what is prepared for C
_FREE[1:, 0, 0, 0] = False


def nearest_process(w: np.ndarray, tol: float = 1e-10, max_iter: int = 20000) -> np.ndarray:
    """Frobenius-nearest W >= 0 with trace 4 that is causally ordered (Dykstra's alternating projections)."""
    free = _FREE.reshape(-1)
    y, q = 0.5 * (w + w.conj().T), np.zeros((16, 16), complex)
    for _ in range(max_iter):
        c = np.where(free, _P4.conj() @ y.reshape(-1), 0)
        c[0] = 1.0                                          # trace 4 = coefficient * tr(I/4)
        a = (_P4.T @ c).reshape(16, 16)
        e, u = np.linalg.eigh(a + q)
        new = (u * np.clip(e, 0, None)) @ u.conj().T
        q += a - new
        done = np.abs(new - y).max() < tol and np.abs(a - new).max() < 10 * tol
        y = new
        if done:
            break
    return y


def metrics(w: np.ndarray) -> dict:
    s = DensityMatrix(w / np.trace(w).real, Space([(n, 2) for n in ("AO", "BI", "BO", "CI")]), validate=False)
    return {"D": cr.mutual_information(s, ("AO", "BI"), ("BO", "CI")), "negativity": cr.negativity(s, ("AO", "BI"))}


# ---------------------------------------------------------------------- circuit model
_KET = np.array([[1, 1], [1, -1], [1, 1j], [1, -1j], [math.sqrt(2), 0], [0, math.sqrt(2)]]) / math.sqrt(2)
_RHO = np.einsum("ka,kb->kab", _KET, _KET.conj())                                    # projectors of the six labels
_EFF = _RHO.reshape(3, 2, 2, 2)                                                      # [basis, outcome]
_EXC = np.diag([0.0, 1.0]).astype(complex)


def circuit_law(maps, mem0: np.ndarray, spam, mem_map=None) -> np.ndarray:
    """P[i, j, k, l, observed b, observed c] of the physical circuits.

    maps = (T1, [T2 | T2 per true outcome]): superoperators (row-major) on system x memory; mem0: initial memory;
    mem_map: evolution of the memory while B is read out; spam = (init error, B: 1|0, 0|1, C: 1|0, 0|1,
    decay 1->0 and excitation 0->1 of the system between B's projection and the next preparation).
    k is the label prepared when the true outcome is 0; a true 1 leaves the orthogonal state."""
    p0, b10, b01, c10, c01, dec, exc = spam
    dm = mem0.shape[0]
    d = 2 * dm
    t1, t2 = maps
    t2 = t2 if isinstance(t2, (list, tuple)) else (t2, t2)
    opp = _RHO[[1, 0, 3, 2, 5, 4]]
    ini = np.einsum("iab,mn->iambn", (1 - p0) * _RHO + p0 * opp, mem0).reshape(6, d * d)
    out = (ini @ t1.T).reshape(6, 2, dm, 2, dm)
    mem = np.einsum("iambn,jxba->ijxmn", out, _EFF).reshape(6, 3, 2, dm * dm)        # unnormalised memory after B
    if mem_map is not None:
        mem = mem @ mem_map.T
    s = np.stack([(1 - exc) * _RHO + exc * opp, (1 - dec) * opp + dec * _RHO], 1)    # [k, true b]
    eye = np.eye(dm * dm).reshape(dm * dm, dm, dm)
    q = []
    for x in (0, 1):
        r = np.einsum("kab,rmn->krambn", s[:, x], eye).reshape(6 * dm * dm, d * d) @ t2[x].T
        q.append(np.einsum("zambm,lcba->zlc", r.reshape(-1, 2, dm, 2, dm), _EFF).reshape(6, dm * dm, 3, 2))
    p = np.einsum("ijxr,xkrlc->ijklxc", mem, np.stack(q), optimize=True).real
    rb, rc = np.array([[1 - b10, b01], [b10, 1 - b01]]), np.array([[1 - c10, c01], [c10, 1 - c01]])
    return np.einsum("ox,uc,ijklxc->ijklou", rb, rc, p, optimize=True)


_SPAM_MAX = np.array([0.5, 0.4, 0.4, 0.4, 0.4, 0.5, 0.5])
_SPAM0 = np.arcsin(np.sqrt(np.array([0.02, 0.05, 0.10, 0.05, 0.10, 0.10, 0.02]) / _SPAM_MAX))


def _spam(v):
    return _SPAM_MAX * np.sin(v) ** 2                                                # bounded errors


def _kraus(v: np.ndarray) -> np.ndarray:
    """Any qubit channel from 32 numbers (isometry by polar normalisation)."""
    a = (v[:16] + 1j * v[16:]).reshape(8, 2)
    e, u = np.linalg.eigh(a.conj().T @ a)
    return (a @ (u / np.sqrt(e)) @ u.conj().T).reshape(4, 2, 2)


def _channel(v: np.ndarray, extra: int = 1) -> np.ndarray:
    return Channel([np.kron(k, np.eye(extra)) for k in _kraus(v)], check=False).superoperator()


_SM, _MM = np.kron(SIGMA_MINUS, I2), np.kron(I2, SIGMA_MINUS)
_SZ, _MZ = np.kron(Z, I2), np.kron(I2, Z)


def _mode_map(v):
    """Memory while B is read out: phase and decay."""
    ph, g = v[0], math.sin(v[1]) ** 2
    k0 = np.diag([1, math.sqrt(1 - g) * np.exp(1j * ph)])
    k1 = math.sqrt(g) * SIGMA_MINUS
    return np.kron(k0, k0.conj()) + np.kron(k1, k1.conj())


@lru_cache(maxsize=256)                                     # the channel parameters leave these exponentials unchanged
def _exponentials(h: bytes, rates: bytes, t: tuple):
    r = np.frombuffer(rates)
    g = generator_matrix(np.frombuffer(h, complex).reshape(4, 4), [(r[0], _SM), (r[1] / 2, _SZ), (r[2], _MM), (r[3] / 2, _MZ)])
    t1 = expm(g * t[0])
    return t1, t1 if t[1] == t[0] else expm(g * t[1])


def _qubit_memory(h, v, t):
    """v = system decay, dephasing, memory decay, dephasing (square roots of rates per ns), memory population, phase, decay."""
    maps = _exponentials(np.asarray(h, complex).tobytes(), (v[:4] ** 2).tobytes(), tuple(t))
    pop = math.sin(v[4]) ** 2 / 2
    return maps, np.diag([1 - pop, pop]).astype(complex), _mode_map(v[5:7])


def model_law(name: str, v: np.ndarray, t) -> np.ndarray:
    spam, v = _spam(v[:7]), v[7:]
    one = np.ones((1, 1), complex)
    if name == "markov":                                    # two arbitrary channels
        return circuit_law((_channel(v[:32]), _channel(v[32:64])), one, spam)
    if name == "markov_backaction":                         # the second channel may depend on the true outcome at B
        return circuit_law((_channel(v[:32]), (_channel(v[32:64]), _channel(v[64:96]))), one, spam)
    h = 0.5 * v[0] * _SZ + v[1] * np.kron(I2, _EXC) + v[2] * 0.5 * (np.kron(X, X) + np.kron(Y, Y))
    maps, mem0, gap = _qubit_memory(h, v[3:10], t)
    if name == "channels_and_memory_qubit":                 # two arbitrary channels AND the memory qubit (contains "markov")
        maps = tuple(_channel(v[10 + 32 * i: 42 + 32 * i], 2) @ m for i, m in enumerate(maps))
    elif name != "memory_qubit":                            # detuned exchange with one qubit (parameters in rad/ns)
        raise ValueError(name)
    return circuit_law(maps, mem0, spam, gap)


def starts(name: str, dev: dict, rng, n: int, markov=None) -> list[np.ndarray]:
    dis = np.sqrt([1 / dev["T1"], max(1 / dev["T2"] - 0.5 / dev["T1"], 1e-7), 1 / dev["T1_memory"],
                   max(1 / dev["T2_memory"] - 0.5 / dev["T1_memory"], 1e-7)])
    out = []
    for k in range(n):
        if name.startswith("markov"):
            m = 3 if name.endswith("backaction") else 2
            out.append(np.r_[(_SPAM0, *(np.r_[np.eye(2).ravel(), np.zeros(28)] + 0.15 * rng.normal(size=32) for _ in range(m)))])
            continue
        delta = 2 * math.pi * (dev["memory_GHz"] - dev["system_GHz"]) * (1 + 0.06 * (k > 0) * rng.normal())
        g = 2 * math.pi * dev["coupling_GHz"] * (1 + 0.3 * (k > 0) * rng.normal())
        mem = np.r_[0.0, delta, g, dis, 0.2, rng.uniform(0, 2 * math.pi), 0.2]
        out.append(np.r_[_SPAM0, mem] if name == "memory_qubit" else np.r_[markov[:7], mem, markov[7:]])
    return out


def deviance(n: np.ndarray, p: np.ndarray) -> np.ndarray:
    """2 sum n ln(n / N p) per circuit [i, j, k, l]."""
    e = n.sum((-1, -2), keepdims=True) * np.clip(p, 1e-12, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 2 * np.where(n > 0, n * np.log(n / e), 0.0).sum((-1, -2))


def fit(name: str, n: np.ndarray, train: np.ndarray, t, dev, rng, n_starts: int, markov=None):
    obs = n[train].astype(float)
    tot = obs.sum((-1, -2), keepdims=True)

    def resid(v):
        e = tot * np.clip(model_law(name, v, t)[train], 1e-12, None)
        with np.errstate(divide="ignore", invalid="ignore"):
            dev2 = 2 * (np.where(obs > 0, obs * np.log(obs / e), 0.0) - (obs - e))
        return (np.sign(obs - e) * np.sqrt(np.clip(dev2, 0, None))).ravel()

    sols = [least_squares(resid, v0, method="trf", x_scale="jac", max_nfev=150, ftol=1e-6, xtol=1e-6) for v0 in starts(name, dev, rng, n_starts, markov)]
    costs = sorted(2 * s.cost for s in sols)
    best = min(sols, key=lambda s: s.cost)
    return best.x, costs


def noise_level(n: np.ndarray) -> float:
    """Model-free overdispersion: B's outcome cannot depend on what is done later, so the 18 repetitions of
    each (preparation, basis) x later basis must agree; chi2 / dof of that comparison (1 = shot noise only)."""
    k = n.sum(-1)[..., 0].astype(float)
    m = n.sum((-1, -2)).astype(float)
    f = (k.sum((2, 3)) / m.sum((2, 3)))[:, :, None, None]
    return float(np.sum((k - m * f) ** 2 / (m * f * (1 - f))) / (6 * 3 * 17))


def tomo_task(args):
    cfg, name, run, n_label, ref = args
    c = cfg["tomo"]
    dev = c["devices"][name]
    t = tuple(float(x) for x in run.split(","))
    ids = sorted(k for k in c["seed_order"])
    rng = np.random.default_rng([check_seed(cfg["seeds"]["tomo"]), ids.index(f"{name} {run}")])
    n = exp_data.relabel(n_label)
    shots = n.sum((-1, -2))
    # -- reconstruction as published, and with the shots of the physical circuits as the normalisation
    w = process_matrix(n_label / n_label.sum((-1, -2), keepdims=True))
    wp = nearest_process(w)
    out = {"set": f"{name} {run}", "shots": [int(shots.min()), int(shots.max())], "W_error": float(np.abs(w - ref["W"]).max()),
           "W_physical_error": float(np.abs(wp - ref["Wp"]).max()), "published": ref["metrics"], "metrics": metrics(wp),
           "metrics_circuit_normalisation": metrics(nearest_process(process_matrix(n_label / shots.max()))),
           "overdispersion": noise_level(n)}
    # -- physical models: one random half of the circuits for the fit, the other half for the score
    order = rng.permutation(6 * 3 * 6 * 3)
    mask = np.zeros(order.size, bool)
    mask[order[: order.size // 2]] = True
    train = mask.reshape(6, 3, 6, 3)
    laws, dv, fits = {}, {}, {}
    for m in c["models"]:
        v, costs = fit(m, n, train, t, dev, rng, c["starts"][m], fits.get("markov"))
        fits[m] = v
        laws[m] = model_law(m, v, t)
        dv[m] = deviance(n, laws[m])
        out.setdefault("models", {})[m] = {
            "train": float(dv[m][train].sum() / (3 * train.sum())), "test": float(dv[m][~train].sum() / (3 * (~train).sum())),
            "test_total_variation": float(np.mean(0.5 * np.abs(n / shots[..., None, None] - laws[m])[~train].sum((-1, -2)))),
            "two_best_starts": costs[:2], "spam": _spam(v[:7]).tolist()}
    v = fits["memory_qubit"][7:]
    out["memory_qubit_parameters"] = {
        "detuning_GHz": v[1] / 2 / math.pi, "coupling_GHz": v[2] / 2 / math.pi, "system_offset_GHz": v[0] / 2 / math.pi,
        "rates_per_us": (1000 * v[3:7] ** 2).tolist(), "memory_population": math.sin(v[7]) ** 2 / 2}
    for m in c["models"]:
        if m != "markov":
            diff = (dv["markov"] - dv[m])[~train]
            boot = diff[rng.integers(0, diff.size, (c["bootstrap"], diff.size))].mean(1)
            out["models"][m]["gain_over_markov"] = [float(diff.mean()), *np.quantile(boot, [0.025, 0.975]).tolist()]
    diff = (dv["markov_backaction"] - dv["channels_and_memory_qubit"])[~train]
    boot = diff[rng.integers(0, diff.size, (c["bootstrap"], diff.size))].mean(1)
    out["memory_over_backaction"] = [float(diff.mean()), *np.quantile(boot, [0.025, 0.975]).tolist()]
    # -- which D does the published pipeline report when the truth is one of the fitted models?
    for m in c["models"]:
        ds = []
        for _ in range(c["synthetic"]):
            s = rng.multinomial(int(shots.max()), np.clip(laws[m], 0, None).reshape(-1, 4) / laws[m].reshape(-1, 4).sum(1, keepdims=True))
            lab = exp_data.relabel(s.reshape(n.shape))
            ds.append(metrics(nearest_process(process_matrix(lab / lab.sum((-1, -2), keepdims=True)), tol=1e-7))["D"])
        out["models"][m]["D_of_synthetic_data"] = [float(np.mean(ds)), *np.quantile(ds, [0.025, 0.975]).tolist()]
    # -- no fit at all: published circuit parameters, without and with the published readout errors
    h = 2 * math.pi * (dev["memory_GHz"] - dev["system_GHz"]) * np.kron(I2, _EXC) \
        + 2 * math.pi * dev["coupling_GHz"] * 0.5 * (np.kron(X, X) + np.kron(Y, Y))
    rates = [(1 / dev["T1"], _SM), (max(1 / dev["T2"] - 0.5 / dev["T1"], 0) / 2, _SZ),
             (1 / dev["T1_memory"], _MM), (max(1 / dev["T2_memory"] - 0.5 / dev["T1_memory"], 0) / 2, _MZ)]
    g = generator_matrix(h, rates)
    r0, r1 = dev["readout"]["B"], dev["readout"]["C"]
    ro = [0.0, 1 - r0[0], 1 - r0[1], 1 - r1[0], 1 - r1[1], 1 - math.exp(-dev["gap_ns"] / dev["T1"]), 0.0]
    fr, dm = math.exp(-dev["gap_ns"] / dev["T2_memory"]), math.exp(-dev["gap_ns"] / dev["T1_memory"])
    ds = {k: [] for k in ("interaction only", "with readout errors", "readout errors, no interaction", "misclassification alone")}
    ground = np.diag([1.0, 0]).astype(complex)
    g0 = generator_matrix(np.zeros((4, 4), complex), rates)
    for dt in np.linspace(-c["time_window"], c["time_window"], c["time_points"]):
        maps = (expm(g * (t[0] + dt)), expm(g * (t[1] + dt)))
        for ph in np.linspace(0, 2 * math.pi, c["phase_points"], endpoint=False):
            gap = np.diag([1, fr * np.exp(-1j * ph), fr * np.exp(1j * ph), dm]).astype(complex)
            gap[0, 3] = 1 - dm
            ds["interaction only"].append(published_metric(circuit_law(maps, ground, np.zeros(7), gap)))
            ds["with readout errors"].append(published_metric(circuit_law(maps, ground, ro, gap)))
    ds["readout errors, no interaction"].append(published_metric(circuit_law((expm(g0 * t[0]), expm(g0 * t[1])), ground, ro)))
    one = np.eye(4, dtype=complex)
    ds["misclassification alone"].append(published_metric(circuit_law((one, one), np.ones((1, 1), complex), [*ro[:5], 0.0, 0.0])))
    out["D_from_published_parameters"] = {k: [min(v), max(v)] for k, v in ds.items()}
    return out


def published_metric(circuits: np.ndarray) -> float:
    """D of the published pipeline (normalisation per label) for exactly known circuit probabilities."""
    lab = exp_data.relabel(circuits)
    return metrics(nearest_process(process_matrix(lab / lab.sum((-1, -2), keepdims=True)), tol=1e-7))["D"]


def tomo_study(cfg: dict, ex) -> dict:
    from scipy.io import loadmat

    root, sha, c = cfg["data"], cfg["sha256"], cfg["tomo"]
    we, wp = (loadmat(exp_data.checked(root, f"nmn_tomo/{f}.mat", sha)) for f in ("Wexp_all", "Wphys_all"))
    rel, neg = (np.load(exp_data.checked(root, f"nmn_tomo/{f}.npy", sha), allow_pickle=False) for f in ("rels", "negs"))
    tasks, k = [], 0
    for name in ("ibm", "uq"):                              # order of the authors' result arrays
        for run, n in exp_data.tomography_counts(root, c["devices"][name]["file"], sha).items():
            key = f"{name}_" + "".join(x[:2] for x in run.split(","))
            ref = {"W": we["Wexp_" + key], "Wp": wp["Wph_" + key], "metrics": {"D": float(np.real(rel[k])), "negativity": float(neg[k])}}
            tasks.append((cfg, name, run, n, ref))
            k += 1
    sets = {r["set"]: r for r in ex.map(tomo_task, tasks)}
    uq = sets["uq 97,97"]
    ok = {"X4": all(r["W_error"] < 1e-9 and r["W_physical_error"] < 1e-3 and abs(r["metrics"]["D"] - r["published"]["D"]) < 2e-3
                    and abs(r["metrics"]["negativity"] - r["published"]["negativity"]) < 1e-3 for r in sets.values()),
          "X5": uq["metrics"]["D"] > uq["models"]["markov"]["D_of_synthetic_data"][2],
          "X6": uq["models"]["channels_and_memory_qubit"]["gain_over_markov"][1] > 0,
          "X7": uq["memory_over_backaction"][1] > 0}
    return {"sets": sets, "ok": ok}


# ====================================================================== coupled phase qubits
def ucsb_axes(signs) -> dict:
    """Rotation before the readout for the labels I, X, Y (the signs are fixed by the published matrix R1)."""
    return {"I": None, "X": ("x", signs[0]), "Y": ("y", signs[1])}


def ucsb_design(settings, signs) -> np.ndarray:
    from ..qhkc_sim.operators import rotation

    u = {k: I2 if a is None else rotation(a[0], a[1] * math.pi / 2) for k, a in ucsb_axes(signs).items()}
    rows = []
    for s in settings:
        full = np.kron(u[s[0]], u[s[1]])
        rows += [np.outer(full[o].conj(), full[o]).conj().ravel() for o in range(4)]          # tr(E rho), row-major rho
    return np.array(rows)


def ucsb_reconstruct(p: np.ndarray, settings, signs, f=None) -> np.ndarray:
    if f is not None:
        one = np.array([[f[0], 1 - f[1]], [1 - f[0], f[1]]])
        p = np.linalg.solve(np.kron(one, one), p.T).T
    return np.linalg.lstsq(ucsb_design(settings, signs), p.ravel().astype(complex), rcond=None)[0].reshape(4, 4)


def ucsb_simulate(c, settings, signs, *, dissipation=True, detuning=(0.0, 0.0), wait=True, t_phi=None) -> np.ndarray:
    """Probabilities [setting, outcome] of the published sequence: pulse on B, free evolution, tomography pulses."""
    space = Space.qubits("A", "B")
    t0, tf, tt = c["pi_pulse"], c["free"], c["tomography_pulse"]
    axes = ucsb_axes(signs)
    if not dissipation:
        diss = []
    elif t_phi is None:
        diss = [x for q in "AB" for x in thermal_relaxation(q, c["T1"], c["T2"])]
    else:
        diss = [x for q in "AB" for x in thermal_relaxation(q, c["T1"])]
    one = np.array([[c["F0"], 1 - c["F1"]], [1 - c["F0"], c["F1"]]])
    out = []
    for s in settings:
        pulses = {"A": [], "B": [(Pulse(math.pi / t0, 0.0, t0, "x"), "B")]}
        for q, k in zip("AB", s):
            if axes[k] is not None:
                pulses[q].append((Pulse(axes[k][1] * math.pi / 2 / tt, t0 + tf, tt, axes[k][0]), q))
        sc = Scenario(basis_state(space, (0, 0)), [Protocol(q, (q,), pulses=pulses[q]) for q in "AB"],
                      [(0.5 * d, Z, q) for d, q in zip(detuning, "AB") if d], diss,
                      [exchange(2 * math.pi * c["S_over_h"] / 2, "A", "B", "xy")])
        end = t0 + tf + (tt if wait or s != "II" else 0.0)
        out.append(np.kron(one, one) @ np.diag(evolve(sc, [0.0, end]).states[-1].matrix).real)
    return np.array(out)


def ucsb_quasistatic(c, settings, signs) -> np.ndarray:
    """Same Ramsey time, but slow detuning noise (Gaussian decay) instead of white noise."""
    t_phi = c["T2"] / math.sqrt(1 - c["T2"] / (2 * c["T1"]))
    x, w = np.polynomial.hermite_e.hermegauss(c["noise_nodes"])
    w = w / w.sum()
    s = math.sqrt(2) / t_phi
    return sum(wa * wb * ucsb_simulate(c, settings, signs, detuning=(s * a, s * b), t_phi=t_phi)
               for a, wa in zip(x, w) for b, wb in zip(x, w))


def ucsb_study(cfg: dict) -> dict:
    c = cfg["ucsb"]
    d = exp_data.ucsb(cfg["data"] + "/ucsb", cfg["sha256"])
    signs = min(((a, b) for a in (1, -1) for b in (1, -1)),
                key=lambda s: np.abs(ucsb_reconstruct(d["p"], d["settings"], s) - d["R1"]).max())
    f = (c["F0"], c["F1"])
    rec = {"R1": ucsb_reconstruct(d["p"], d["settings"], signs), "R2": ucsb_reconstruct(d["p"], d["settings"], signs, f)}
    err = {k: float(np.abs(rec[k] - d[k]).max()) for k in rec}
    psi = np.array([0, 1, -1j, 0]) / math.sqrt(2)
    root_f = lambda r: math.sqrt(max(np.vdot(psi, r @ psi).real, 0.0))                 # noqa: E731

    def formation(r):
        e, u = np.linalg.eigh(0.5 * (r + r.conj().T))
        e = np.clip(e, 0, None)
        con = cr.concurrence(DensityMatrix((u * e / e.sum()) @ u.conj().T, Space.qubits("A", "B")))
        q = (1 + math.sqrt(1 - con ** 2)) / 2
        return con, float(sum(-x * math.log2(x) for x in (q, 1 - q) if x > 0))

    def describe(p):
        raw, cor = ucsb_reconstruct(p, d["settings"], signs), ucsb_reconstruct(p, d["settings"], signs, f)
        con, eof = formation(cor)
        return {"rms": float(np.sqrt(np.mean((p - d["p"])[:, 1:] ** 2))), "largest": float(np.abs((p - d["p"])[:, 1:]).max()),
                "F_raw": root_f(raw), "F_corrected": root_f(cor), "concurrence": con, "entanglement_of_formation": eof,
                "smallest_eigenvalue": float(np.linalg.eigvalsh(cor)[0])}

    sim = {"markov": ucsb_simulate(c, d["settings"], signs), "quasistatic": ucsb_quasistatic(c, d["settings"], signs),
           "markov, no wait after II": ucsb_simulate(c, d["settings"], signs, wait=False),
           "no decoherence": ucsb_simulate(c, d["settings"], signs, dissipation=False)}
    mixture = np.diag([0, 0.5, 0.5, 0]).astype(complex)
    one = np.array([[f[0], 1 - f[1]], [1 - f[0], f[1]]])
    sim["incoherent mixture (control)"] = ((ucsb_design(d["settings"], signs) @ mixture.ravel()).real.reshape(-1, 4)) @ np.kron(one, one).T
    models = {k: describe(p) for k, p in sim.items()}
    pub = c["published"]
    ok = {"X8": max(err.values()) <= 5e-4 and round(root_f(d["R1"]), 2) == pub["F_raw"] and round(root_f(d["R2"]), 2) == pub["F_corrected"],
          "X9": all(abs(models[k]["F_corrected"] - pub["F_corrected"]) <= 0.05 and models[k]["rms"] < min(models["no decoherence"]["rms"],
                    models["incoherent mixture (control)"]["rms"]) for k in ("markov", "quasistatic"))}
    return {"signs": signs, "matrix_error": err, "data": describe(d["p"]), "models": models, "ok": ok,
            "probabilities": {"data": d["p"].tolist(), **{k: v.tolist() for k, v in sim.items()}}, "settings": d["settings"]}


# ====================================================================== study
def run(cfg: dict):
    with ProcessPoolExecutor(cfg["workers"]) as ex:
        bell, ucsb = ex.submit(bell_study, cfg), ex.submit(ucsb_study, cfg)
        tomo = tomo_study(cfg, ex)
        parts = {"bell": bell.result(), "tomo": tomo, "ucsb": ucsb.result()}
    verdict = {}
    for p in parts.values():
        verdict.update(p.pop("ok"))
    return {**parts, "verdict": {k: bool(verdict[k]) for k in sorted(verdict)}}, {}


def figures(res, arrays, out) -> None:
    fig, (a, b, c) = common.axes(3, 4.9)
    sets = res["bell"]["sets"]
    y = np.arange(len(sets))
    a.errorbar([s["S"] for s in sets.values()], y, xerr=[s["dS"] for s in sets.values()], fmt="o", color=common.COLORS[0], capsize=3, label="experiment")
    for i, (m, name) in enumerate((("isotropic", "predicted, isotropic noise"), ("zz_maximal", "predicted, ZZ stronger"))):
        a.plot([s["models"][m]["S"] for s in sets.values()], y + 0.12 * (i + 1), common.MARKERS[i + 1], color=common.COLORS[i + 1], label=name)
    a.plot([s["dephased"]["S"] for s in sets.values()], y, "x", color="#555555", label="same pair without coherence")
    a.axvline(2, color="#555555", lw=1, ls="--")
    a.set(yticks=y, yticklabels=list(sets), xlabel="CHSH value S", title="Bell tests (1.3 km)", ylim=(-0.6, len(sets) + 0.6))
    a.legend(frameon=False, fontsize=8, loc="upper left")
    t = res["tomo"]["sets"]
    y = np.arange(len(t))
    names = {"markov": "Markov + readout errors", "markov_backaction": "+ outcome-dependent channel", "memory_qubit": "one memory qubit",
             "channels_and_memory_qubit": "any channels + memory qubit"}
    for i, (m, lab) in enumerate(names.items()):
        b.semilogx([r["models"][m]["test"] for r in t.values()], y, common.MARKERS[i], color=common.COLORS[i], label=lab)
    b.plot([r["overdispersion"] for r in t.values()], y, "|", ms=12, color="#333333", label="model-free drift level")
    b.set(yticks=y, yticklabels=[k.replace("ibm ", "ibm\n").replace("uq ", "uq\n") for k in t], xlabel="deviance / dof on held-out circuits", title="Process tomography")
    b.tick_params(axis="y", labelsize=7)
    b.legend(frameon=False, fontsize=7)
    u = res["ucsb"]["probabilities"]
    d = np.array(u["data"])[:, 1:]
    lim = [0.05, 0.45]
    c.plot(lim, lim, color="#999999", lw=1)
    for i, m in enumerate(("markov", "quasistatic", "incoherent mixture (control)")):
        c.plot(np.array(u[m])[:, 1:].ravel(), d.ravel(), common.MARKERS[i], color=common.COLORS[i], label=m, alpha=0.8)
    c.set(xlabel="simulated probability", ylabel="measured probability", title="Exchange-coupled phase qubits")
    c.legend(frameon=False, fontsize=8)
    fig.savefig(out / "experiments.png", dpi=150)


def report(res: dict) -> str:
    c, bell, tomo, u = res["config"], res["bell"], res["tomo"]["sets"], res["ucsb"]
    L = ["# QHKC-sim v3, этап C: сравнение с опубликованными экспериментами (таблицы прогона)", "",
         f"Коммит `{res['commit']}`, {res['seconds']:.0f} с.", "", "## Предсказания", ""]
    L += common.verdict_table(c["predictions"], res["verdict"])
    L += ["", "## Опыты Белла (Делфт): воспроизведение опубликованных чисел", "", "| Прогон | событий | n | k | S | p (полный анализ) |", "|---|---|---|---|---|---|"]
    L += [f"| {k} | {r['recorded']} | {r['n']} | {r['k']} | {r['S']:.3f} ± {r['dS']:.3f} | {r['p']:.3f} |" for k, r in bell["runs"].items()]
    L += ["", "## Опыты Белла: предсказание без подгонки", "", "| Набор | n | S опыт | S изотропный шум (p) | S сильнее по ZZ (p) | S при F ± ошибка | без когерентности S (p) |", "|---|---|---|---|---|---|---|"]
    for k, s in bell["sets"].items():
        m = s["models"]
        L.append(f"| {k} | {s['n']} | {s['S']:.2f} ± {s['dS']:.2f} | {m['isotropic']['S']:.2f} ({m['isotropic']['p']:.3f}) | {m['zz_maximal']['S']:.2f} ({m['zz_maximal']['p']:.3f}) | "
                 f"{s['S_at_fidelity_limits'][0]:.2f}…{s['S_at_fidelity_limits'][1]:.2f} | {s['dephased']['S']:.2f} ({s['dephased']['p']:.4f}) |")
    j = bell["joint"]["psi- of both runs"]
    L += ["", "ψ⁻ двух прогонов вместе: " + ", ".join(f"{k} G = {v['G']:.1f}, p = {v['p']:.4f}" for k, v in j.items()) + ".",
          "", "## Опыты Белла: зависит ли исход от чужой настройки", "", "| Данные | чей исход | своя настройка | n | разность частот | σ | p (Фишер) |", "|---|---|---|---|---|---|---|"]
    rows = [(k, s["signalling"]) for k, s in bell["sets"].items()] + [(f"{k}, все записи", r["signalling"]) for k, r in bell["runs"].items()]
    L += [f"| {k} | {t['who']} | {t['own_setting']} | {t['n']} | {t['difference']:+.3f} | {t['sigma']:.3f} | {t['p']:.3f} |" for k, ts in rows for t in ts]
    L += ["", f"Тестов {bell['signalling_tests']}, наименьшее p × число тестов = {bell['smallest_p_times_tests']:.2f}.",
          "", "## Томография процесса: воспроизведение", "", "| Набор | снимков на схему | ошибка W | ошибка физической W | D (публ.) | D | D при верной нормировке | отрицательность (публ.) | разброс без модели, χ²/ст. св. |", "|" + "---|" * 9]
    L += [f"| {k} | {r['shots'][0]} | {r['W_error']:.1e} | {r['W_physical_error']:.1e} | {r['published']['D']:.4f} | {r['metrics']['D']:.4f} | {r['metrics_circuit_normalisation']['D']:.4f} | "
          f"{r['metrics']['negativity']:.4f} ({r['published']['negativity']:.4f}) | {r['overdispersion']:.2f} |" for k, r in tomo.items()]
    ms = c["tomo"]["models"]
    L += ["", "## Томография процесса: модели на отложенной половине схем", "", "Девианс на степень свободы (обучение / проверка) и среднее расстояние полной вариации на проверке.", "",
          "| Набор | " + " | ".join(ms) + " |", "|" + "---|" * (len(ms) + 1)]
    L += [f"| {k} | " + " | ".join(f"{r['models'][m]['train']:.1f} / {r['models'][m]['test']:.1f}; {r['models'][m]['test_total_variation']:.4f}" for m in ms) + " |" for k, r in tomo.items()]
    L += ["", "Выигрыш девианса на схему (95 % бутстреп):", "", "| Набор | каналы + кубит памяти против марковской | обратное действие против марковской | каналы + кубит памяти против обратного действия |", "|---|---|---|---|"]
    ci = lambda v: f"{v[0]:.2f} [{v[1]:.2f}; {v[2]:.2f}]"                             # noqa: E731
    L += [f"| {k} | {ci(r['models']['channels_and_memory_qubit']['gain_over_markov'])} | {ci(r['models']['markov_backaction']['gain_over_markov'])} | {ci(r['memory_qubit_over_backaction'])} |" for k, r in tomo.items()]
    L += ["", "Какое D выдаёт опубликованная обработка, если истинна подогнанная модель (среднее [95 %]):", "",
          "| Набор | D опыта | " + " | ".join(ms) + " |", "|" + "---|" * (len(ms) + 2)]
    L += [f"| {k} | {r['metrics']['D']:.3f} | " + " | ".join("{:.3f} [{:.3f}; {:.3f}]".format(*r["models"][m]["D_of_synthetic_data"]) for m in ms) + " |" for k, r in tomo.items()]
    L += ["", "Без всякой подгонки, только по опубликованным параметрам прибора (размах по неизвестной фазе памяти за время считывания и по допуску времени):", "",
          "| Набор | D опыта | только взаимодействие | взаимодействие и ошибки считывания | ошибки считывания и релаксация, без взаимодействия | одни ошибки считывания |", "|---|---|---|---|---|---|"]
    rg = lambda v: f"{v[0]:.4f}…{v[1]:.4f}"                                           # noqa: E731
    for k, r in tomo.items():
        q = r["D_from_published_parameters"]
        L.append(f"| {k} | {r['metrics']['D']:.3f} | {rg(q['interaction only'])} | {rg(q['with readout errors'])} | {q['readout errors, no interaction'][0]:.4f} | {q['misclassification alone'][0]:.4f} |")
    L += ["", "Параметры подогнанного кубита памяти:", "", "| Набор | расстройка, ГГц | связь, ГГц | заселённость памяти | ошибки: приготовление; B 1\\|0, 0\\|1; C 1\\|0, 0\\|1; распад, возбуждение |", "|---|---|---|---|---|"]
    for k, r in tomo.items():
        q = r["memory_qubit_parameters"]
        L.append(f"| {k} | {q['detuning_GHz']:.4f} | {q['coupling_GHz']:.4f} | {q['memory_population']:.3f} | " + ", ".join(f"{x:.3f}" for x in r["models"]["memory_qubit"]["spam"]) + " |")
    L += ["", "## Два фазовых кубита с обменной связью (Санта-Барбара)", "", f"Знаки поворотов томографии (по R1): X {u['signs'][0]:+d}, Y {u['signs'][1]:+d}. Ошибка восстановления R1 {u['matrix_error']['R1']:.1e}, R2 {u['matrix_error']['R2']:.1e}.", "",
          "| | СКО 27 вероятностей | наибольшее | F без поправки | F с поправкой | согласованность | запутанность формирования | мин. собств. число |", "|" + "---|" * 8]
    L += [f"| {k} | {m['rms']:.3f} | {m['largest']:.3f} | {m['F_raw']:.3f} | {m['F_corrected']:.3f} | {m['concurrence']:.2f} | {m['entanglement_of_formation']:.2f} | {m['smallest_eigenvalue']:+.3f} |"
          for k, m in {"опыт": u["data"], **u["models"]}.items()]
    return "\n".join(L + ["", "![experiments](experiments.png)", ""])


if __name__ == "__main__":
    common.study_main(__doc__, run, report, figures)
