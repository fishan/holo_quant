"""R2: own NumPy/SciPy engine in a different formalism (no density-matrix library, no superoperator
exponentials).

State representation
    A branch of the outcome tree is an UNNORMALISED purification M (D x r): the system state is
    sigma = M M^+, the branch probability is ||M||_F^2, and the columns span an abstract environment
    (purifying reference + pointer registers of past operations).

Operations (Stinespring / von Neumann pointer model)
    An event with outcomes k and Kraus operators K_{k,m} couples the system to a fresh pointer register:
    V|psi> = sum_{k,m} K_{k,m}|psi> (x) |k, m>. Reading the pointer gives outcome k: the branch keeps the
    block [K_{k,1} M, K_{k,2} M, ...] (pointer index m appended to the environment). A non-selective
    operation keeps all blocks of the single branch. The environment is then compressed to rank <= D by
    a QR factorisation (M -> R^+ with M^+ = Q R), which leaves M M^+ unchanged.

Dynamics
    closed segments: U(t) from the Schroedinger ODE dU/dt = -i H(t) U (DOP853), M -> U M;
    open segments  : GKSL ODE for sigma = M M^+ (DOP853, matrix form), then re-purification by
                     eigendecomposition;
    process steps  : column-major superoperator from the ODE dT/dt = L_c(t) T (no expm anywhere).

Embedding of local operators
    Explicit permutation matrices: embed(op, axes) = P^T (op (x) I_rest) P.

Partial trace
    Gram matrix of the reshaped purification: move the kept tensor axes of M to the front, reshape to
    (d_keep, -1), sigma_keep = T T^+.

Correlation measures (own formulas, deliberately different numerics from qhkc_sim):
    concurrence via the Uhlmann form lambda_i = eig sqrt(sqrt(rho) rho~ sqrt(rho)) (Wootters 1998);
    CHSH via the singular values of the correlation matrix (Horodecki 1995);
    entropies from eigvalsh.
"""
from __future__ import annotations

from math import prod

import numpy as np
from scipy.integrate import solve_ivp

from . import spec as S

RTOL, ATOL = 1e-12, 1e-14
PRUNE = 1e-14
SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
SZ = np.array([[1, 0], [0, -1]], dtype=complex)
PAULIS = (SX, SY, SZ)


# ---------------------------------------------------------------------- linear algebra (own)
def permutation(dims, front) -> np.ndarray:
    """P with (P v)[j] = v[src[j]]: brings the tensor axes ``front`` (in that order) to the front."""
    n = len(dims)
    order = list(front) + [i for i in range(n) if i not in front]
    src = np.transpose(np.arange(prod(dims)).reshape(dims), order).reshape(-1)
    p = np.zeros((len(src), len(src)))
    p[np.arange(len(src)), src] = 1.0
    return p


def embed(op, dims, axes) -> np.ndarray:
    op = np.asarray(op, dtype=complex)
    rest = prod(dims) // op.shape[0]
    p = permutation(dims, axes)
    return p.T @ np.kron(op, np.eye(rest)) @ p


def psd_sqrt(m) -> np.ndarray:
    w, v = np.linalg.eigh(0.5 * (m + m.conj().T))
    return (v * np.sqrt(np.clip(w, 0, None))) @ v.conj().T


def purify(rho) -> np.ndarray:
    w, v = np.linalg.eigh(0.5 * (rho + rho.conj().T))
    keep = w > 1e-15 * max(1.0, float(np.abs(w).max()))
    if not keep.any():
        return np.zeros((rho.shape[0], 1), dtype=complex)
    return v[:, keep] * np.sqrt(w[keep])


def compress(m) -> np.ndarray:
    if m.shape[1] <= m.shape[0]:
        return m
    _, r = np.linalg.qr(m.conj().T)
    return r.conj().T


def gram_reduced(m, dims, keep_axes) -> np.ndarray:
    t = m.reshape(list(dims) + [m.shape[1]])
    n = len(dims)
    order = list(keep_axes) + [i for i in range(n + 1) if i not in keep_axes]
    dk = prod(dims[a] for a in keep_axes)
    t = np.transpose(t, order).reshape(dk, -1)
    return t @ t.conj().T


def entropy_bits(rho) -> float:
    w = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
    w = w[w > 1e-15]
    return float(-np.sum(w * np.log2(w)))


def concurrence(rho) -> float:
    yy = np.kron(SY, SY)
    tilde = yy @ rho.conj() @ yy
    sq = psd_sqrt(rho)
    lam = np.sort(np.linalg.eigvalsh(psd_sqrt(sq @ tilde @ sq)))[::-1]
    return float(max(0.0, lam[0] - lam[1] - lam[2] - lam[3]))


def corr_matrix(rho) -> np.ndarray:
    return np.array([[np.trace(np.kron(a, b) @ rho).real for b in PAULIS] for a in PAULIS])


def chsh(rho) -> float:
    s = np.linalg.svd(corr_matrix(rho), compute_uv=False)
    return float(2 * np.sqrt(s[0] ** 2 + s[1] ** 2))


def ptrace_operator(x, dims, keep_axis) -> np.ndarray:
    """Partial trace of a (possibly non-Hermitian) operator onto ONE subsystem."""
    n = len(dims)
    t = x.reshape(list(dims) * 2)
    order = [keep_axis] + [i for i in range(n) if i != keep_axis]
    t = np.transpose(t, order + [n + i for i in order])
    dk, rest = dims[keep_axis], prod(dims) // dims[keep_axis]
    return np.einsum("arbr->ab", t.reshape(dk, rest, dk, rest))


# ---------------------------------------------------------------------- engine
class DilationEngine:
    name = "R2_dilation"

    def __init__(self, spec: dict) -> None:
        self.spec = S.validate(spec)
        self.names, self.dims = S.names(spec), S.dims(spec)
        self.D = prod(self.dims)
        ax = lambda on: [self.names.index(n) for n in on]           # noqa: E731
        self.hterms = [(t["coef"], embed(S.dec(t["op"]), self.dims, ax(t["on"]))) for t in spec.get("hamiltonian", [])]
        self.dterms = [(t["coef"], embed(S.dec(t["op"]), self.dims, ax(t["on"]))) for t in spec.get("dissipators", [])]
        self.events = [dict(ev, _kraus=[[embed(S.dec(k), self.dims, ax(ev["on"])) for k in b] for b in ev["branches"]])
                       for ev in spec.get("events", [])]
        self.ax = ax

    # ------------------------------------------------------------------ generators
    def _h(self, t: float) -> np.ndarray:
        h = np.zeros((self.D, self.D), dtype=complex)
        for c, m in self.hterms:
            v = S.coef_value(c, t)
            if v:
                h += v * m
        return h

    def _jumps(self, t: float):
        return [(S.coef_value(c, t), m) for c, m in self.dterms if S.coef_value(c, t) > 0]

    def _open(self, a: float, b: float) -> bool:
        return any(S.coef_active(c, a, b) for c, _ in self.dterms)

    def _smooth(self, a: float, b: float) -> bool:
        return any(S.coef_smooth(c) and S.coef_active(c, a, b) for c, _ in self.hterms)

    def _max_step(self, a, b):
        return (b - a) / 64 if self._smooth(a, b) else np.inf

    def _probe(self, a: float, b: float) -> float:
        """Time at which piecewise-constant coefficients are sampled (interior of [a, b))."""
        return 0.5 * (a + b)

    def unitary(self, a: float, b: float) -> np.ndarray:
        D = self.D
        smooth = self._smooth(a, b)
        h_const = None if smooth else self._h(self._probe(a, b))

        def f(t, y):
            h = self._h(t) if smooth else h_const
            return (-1j * (h @ y.reshape(D, D))).reshape(-1)

        sol = solve_ivp(f, (a, b), np.eye(D, dtype=complex).reshape(-1), method="DOP853", rtol=RTOL, atol=ATOL,
                        max_step=self._max_step(a, b))
        if not sol.success:
            raise RuntimeError(sol.message)
        return sol.y[:, -1].reshape(D, D)

    def gksl(self, rho: np.ndarray, a: float, b: float) -> np.ndarray:
        D = self.D
        smooth = self._smooth(a, b)
        tm = self._probe(a, b)
        h_c, j_c = self._h(tm), [(g, l, l.conj().T @ l) for g, l in self._jumps(tm)]

        def f(t, y):
            r = y.reshape(D, D, order="F")
            h = self._h(t) if smooth else h_c
            out = -1j * (h @ r - r @ h)
            for g, l, ll in j_c:
                out += g * (l @ r @ l.conj().T - 0.5 * (ll @ r + r @ ll))
            return out.reshape(-1, order="F")

        sol = solve_ivp(f, (a, b), rho.reshape(-1, order="F"), method="DOP853", rtol=RTOL, atol=ATOL,
                        max_step=self._max_step(a, b))
        if not sol.success:
            raise RuntimeError(sol.message)
        return sol.y[:, -1].reshape(D, D, order="F")

    def superoperator(self, a: float, b: float) -> np.ndarray:
        """Column-major superoperator of the generator on [a, b] (piecewise constant coefficients or smooth H)."""
        D = self.D
        eye = np.eye(D, dtype=complex)
        smooth = self._smooth(a, b)
        tm = self._probe(a, b)

        def gen(t):
            h = self._h(t)
            g = -1j * (np.kron(eye, h) - np.kron(h.T, eye))
            for rate, l in self._jumps(tm):
                ll = l.conj().T @ l
                g += rate * (np.kron(l.conj(), l) - 0.5 * np.kron(eye, ll) - 0.5 * np.kron(ll.T, eye))
            return g

        g_c = gen(tm)

        def f(t, y):
            g = gen(t) if smooth else g_c
            return (g @ y.reshape(D * D, D * D)).reshape(-1)

        sol = solve_ivp(f, (a, b), np.eye(D * D, dtype=complex).reshape(-1), method="DOP853", rtol=RTOL, atol=ATOL,
                        max_step=self._max_step(a, b))
        if not sol.success:
            raise RuntimeError(sol.message)
        return sol.y[:, -1].reshape(D * D, D * D)

    # ------------------------------------------------------------------ outcome tree
    def _initial(self) -> np.ndarray:
        ini = self.spec["initial"]
        if ini["kind"] == "ket":
            return S.dec(ini["data"]).reshape(-1, 1).astype(complex)
        return purify(S.dec(ini["data"]))

    def _apply_event(self, branches, ev):
        multi = len(ev["_kraus"]) > 1
        out = []
        for key, m in branches:
            for k, ks in enumerate(ev["_kraus"]):
                mk = compress(np.hstack([kk @ m for kk in ks]))
                if np.vdot(mk, mk).real > PRUNE:
                    out.append((key + ((ev["label"], k),) if multi else key, mk))
        return out

    def run(self) -> dict:
        spec = self.spec
        times = [float(t) for t in spec["times"]]
        want = set(times)
        branches = [((), self._initial())]
        t_now = times[0]
        snaps = {}
        for t in S.timeline(spec):
            if t > t_now:
                if self._open(t_now, t):
                    new = []
                    for key, m in branches:
                        new.append((key, purify(self.gksl(m @ m.conj().T, t_now, t))))
                    branches = new
                else:
                    u = self.unitary(t_now, t)
                    branches = [(key, u @ m) for key, m in branches]
                t_now = t
            for ev in (e for e in self.events if float(e["time"]) == t):
                branches = self._apply_event(branches, ev)
            if t in want:
                snaps[t] = self._observe(branches)
        return {"engine": self.name, "times": times, "states": [snaps[t] for t in times]}

    # ------------------------------------------------------------------ observables
    def _reduced(self, branches, sub):
        return sum(gram_reduced(m, self.dims, self.ax(sub)) for _, m in branches)

    def _observe(self, branches) -> dict:
        obs = self.spec.get("observe", {})
        rho = sum(m @ m.conj().T for _, m in branches)
        red = {",".join(s): self._reduced(branches, s) for s in obs.get("reduced", [])}
        metrics = {}
        for a, b in obs.get("pairs", []):
            r = self._reduced(branches, [a, b])
            metrics[f"concurrence:{a},{b}"] = concurrence(r)
            metrics[f"chsh:{a},{b}"] = chsh(r)
            metrics[f"corr:{a},{b}"] = corr_matrix(r)
            for q in (a, b):
                rq = self._reduced(branches, [q])
                metrics[f"bloch:{q}"] = np.array([np.trace(s @ rq).real for s in PAULIS])
        for a, b in obs.get("mi", obs.get("pairs", [])):
            metrics[f"mi:{a},{b}"] = (entropy_bits(self._reduced(branches, [a])) + entropy_bits(self._reduced(branches, [b]))
                                      - entropy_bits(self._reduced(branches, [a, b])))
        joint = {}
        for j in obs.get("joint", []):
            r = self._reduced(branches, j["on_a"] + j["on_b"])
            joint[j["name"]] = np.array([[np.trace(np.kron(S.dec(ea), S.dec(eb)) @ r).real for eb in j["effects_b"]]
                                         for ea in j["effects_a"]])
        br = {}
        for key, m in branches:
            p = float(np.vdot(m, m).real)
            br[S.history_key(key)] = {"p": p, "reduced": {",".join(s): gram_reduced(m, self.dims, self.ax(s)) / p
                                                          for s in obs.get("conditional_reduced", [])}}
        return {"rho": rho, "reduced": red, "metrics": metrics, "joint": joint, "branches": br}

    # ------------------------------------------------------------------ process (operator formalism)
    def _step_maps(self):
        """Column-major superoperators of the scenario between consecutive slots (events non-selective)."""
        proc = self.spec["process"]
        slots = [float(t) for t in proc["slots"]]
        D = self.D
        steps = []
        for a, b in zip(slots[:-1], slots[1:]):
            evs = [e for e in self.events if a <= float(e["time"]) < b]
            pts = sorted({a, b} | {float(e["time"]) for e in evs} | {x for x in S.breakpoints(self.spec) if a < x < b})
            t_sup = np.eye(D * D, dtype=complex)
            for t0, t1 in zip(pts[:-1], pts[1:]):
                for e in (e for e in evs if float(e["time"]) == t0):
                    ev_s = sum(np.kron(k.conj(), k) for br in e["_kraus"] for k in br)
                    t_sup = ev_s @ t_sup
                t_sup = self.superoperator(t0, t1) @ t_sup
            steps.append(t_sup)
        return steps

    def process_outputs(self) -> dict:
        proc = self.spec["process"]
        sys_ax = self.names.index(proc["system"])
        steps = self._step_maps()
        D = self.D
        rho0 = S.initial_matrix(self.spec)
        out = {}
        for probe in proc["probes"]:
            x = rho0.astype(complex)
            for j, kraus in enumerate(probe["maps"]):
                ks = [embed(S.dec(k), self.dims, [sys_ax]) for k in kraus]
                x = sum(k @ x @ k.conj().T for k in ks)
                x = (steps[j] @ x.reshape(-1, order="F")).reshape(D, D, order="F")
            out[probe["name"]] = ptrace_operator(x, self.dims, sys_ax)
        return out

    def process_tomography(self) -> np.ndarray:
        """Upsilon on (o_0, i_0, ..., o_{K-1}, i_{K-1}, out) from the outputs of matrix-unit interventions
        X -> |i><o| X |o'><i'| (Choi |o i><o' i'|): Upsilon block = rho_out / d^K."""
        proc = self.spec["process"]
        sys_ax = self.names.index(proc["system"])
        d = self.dims[sys_ax]
        steps = self._step_maps()
        K = len(steps)
        D = self.D
        units = [[embed(np.outer(np.eye(d)[i], np.eye(d)[o]), self.dims, [sys_ax]) for i in range(d)] for o in range(d)]
        # xs[(row multi-index, col multi-index)] -> operator; process slot by slot
        xs = {((), ()): S.initial_matrix(self.spec).astype(complex)}
        for j in range(K):
            new = {}
            for (r, c), x in xs.items():
                for o in range(d):
                    for i in range(d):
                        left = units[o][i] @ x
                        for o2 in range(d):
                            for i2 in range(d):
                                y = left @ units[o2][i2].conj().T
                                y = (steps[j] @ y.reshape(-1, order="F")).reshape(D, D, order="F")
                                new[(r + (o, i), c + (o2, i2))] = y
            xs = new
        n = 2 * K + 1
        ups = np.zeros((d,) * (2 * n), dtype=complex)
        for (r, c), x in xs.items():
            block = ptrace_operator(x, self.dims, sys_ax) / d ** K
            for a in range(d):
                for b in range(d):
                    ups[r + (a,) + c + (b,)] = block[a, b]
        return ups.reshape(d ** n, d ** n)
