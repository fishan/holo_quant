"""Stage C1 (states, channels, measurements) and C2 (strict no-signalling series) of the v3 validation.

    PYTHONPATH=src python -m holo_quant.qhkc_v3.stage_c12 --config configs/qhkc_sim_v3_stage_c12.json --out DIR

C2 never assumes that Bob's state is unchanged: Alice's operation is applied to the full rho_AB through
qhkc_sim, the partial trace is taken from the resulting full matrix, and the result is compared with a
separately evolved run in which Alice does nothing. The positive controls go through the same code.
"""
from __future__ import annotations

from . import check_seed, common                       # common first: limits BLAS threads

import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.linalg import expm

from ..qhkc_ref.engine_dilation import embed as ref_embed
from ..qhkc_ref.engine_dilation import gram_reduced, purify
from ..qhkc_sim import channels as ch
from ..qhkc_sim import measurement as ms
from ..qhkc_sim.correlations import trace_distance
from ..qhkc_sim.linalg import PhysicalityError
from ..qhkc_sim.operators import X, Y, Z, destroy
from ..qhkc_sim.space import Space
from ..qhkc_sim.state import DensityMatrix
from ..qhkc_sim.states import bell, partially_entangled

EPS = np.finfo(float).eps


def ginibre(rng, n, k):
    return rng.normal(size=(n, k)) + 1j * rng.normal(size=(n, k))


def random_unitary(rng, d):
    q, r = np.linalg.qr(ginibre(rng, d, d))
    return q * (np.diag(r) / np.abs(np.diag(r)))


def maxabs(a, b) -> float:
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))


class Worst(dict):
    def note(self, key, value) -> None:
        self[key] = max(self.get(key, 0.0), float(value))


# ====================================================================== C1
def math_states(rng, n) -> dict:
    w = Worst()
    for dims in ([2, 2], [2, 3], [3, 3], [2, 2, 3], [2, 3, 2, 2]):
        names = [f"S{i}" for i in range(len(dims))]
        space = Space(zip(names, dims))
        D = space.dim
        for i in range(n):
            g = ginibre(rng, D, (1, 2, D)[i % 3])
            if i % 2:                                                       # Bures ensemble
                g = (np.eye(D) + random_unitary(rng, D)) @ g
            rho = DensityMatrix(g @ g.conj().T / np.linalg.norm(g) ** 2, space)
            for mask in range(1, 2 ** len(dims) - 1):
                keep = [j for j in range(len(dims)) if mask >> j & 1]
                red = rho.ptrace([names[j] for j in keep])
                p = red.physicality()
                w.note("hermiticity", p["hermiticity_error"])
                w.note("trace", p["trace_error"])
                w.note("negativity of spectrum", -p["min_eigenvalue"])
                w.note("partial trace vs Gram form", maxabs(red.matrix, gram_reduced(purify(rho.matrix), dims, keep)))
                dk = red.space.dim
                for a in range(dk):                                          # defining property on matrix units
                    for b in range(dk):
                        e = np.zeros((dk, dk))
                        e[b, a] = 1.0
                        w.note("Tr[(X x I) rho] = Tr[X rho_red]",
                               abs(np.trace(ref_embed(e, dims, keep) @ rho.matrix) - red.matrix[a, b]))
            if len(dims) > 2:
                w.note("order of partial traces", maxabs(rho.ptrace(names[:2]).ptrace(names[0]).matrix,
                                                         rho.ptrace([names[0], names[2]]).ptrace(names[0]).matrix))
            perm = list(rng.permutation(len(dims)))
            w.note("reordering of subsystems", maxabs(rho.permute([names[j] for j in perm]).ptrace(names[0]).matrix,
                                                      rho.ptrace(names[0]).matrix))
    return dict(w)


def closed_forms():
    """(channel, closed-form action on a 2 x 2 matrix)."""
    out = []
    for p in (0.0, 0.1, 0.5, 0.9, 1.0):
        out.append((ch.depolarizing(p), lambda r, p=p: (1 - p) * r + p * np.trace(r) * np.eye(2) / 2))
        out.append((ch.dephasing(p), lambda r, p=p: np.array([[r[0, 0], (1 - p) * r[0, 1]], [(1 - p) * r[1, 0], r[1, 1]]])))
        out.append((ch.amplitude_damping(p), lambda r, g=p: np.array(
            [[r[0, 0] + g * r[1, 1], math.sqrt(1 - g) * r[0, 1]], [math.sqrt(1 - g) * r[1, 0], (1 - g) * r[1, 1]]])))
        for q in (0.0, 0.3, 1.0):
            out.append((ch.generalized_amplitude_damping(p, q), lambda r, g=p, q=q: np.array(
                [[(1 - g) * r[0, 0] + g * q * np.trace(r), math.sqrt(1 - g) * r[0, 1]],
                 [math.sqrt(1 - g) * r[1, 0], (1 - g) * r[1, 1] + g * (1 - q) * np.trace(r)]])))
        out.append((ch.erasure(p), lambda r, p=p: np.block([[(1 - p) * r, np.zeros((2, 1))],
                                                            [np.zeros((1, 2)), p * np.trace(r) * np.eye(1)]])))
        out.append((ch.pauli_channel(p / 2, p / 3, p / 6), lambda r, p=p: (1 - p) * r + p / 2 * X @ r @ X
                    + p / 3 * Y @ r @ Y + p / 6 * Z @ r @ Z))
    for t, t1, t2, n in ((0.3, 1.0, 1.5, 0.0), (2.0, 1.0, 0.7, 0.0), (0.7, 2.0, 1.0, 0.4)):
        def relax(r, t=t, t1=t1, t2=t2, n=n):
            e, eq = math.exp(-(2 * n + 1) * t / t1), n / (2 * n + 1) * np.trace(r)
            p1 = eq + (r[1, 1] - eq) * e
            return np.array([[np.trace(r) - p1, r[0, 1] * math.exp(-t / t2)], [r[1, 0] * math.exp(-t / t2), p1]])
        out.append((ch.thermal_relaxation(t, t1, t2, n), relax))
    return out


def math_channels(rng, n) -> dict:
    w = Worst()
    lib = [c for c, _ in closed_forms()]
    for c, f in closed_forms():
        for a in range(2):
            for b in range(2):
                e = np.zeros((2, 2), dtype=complex)
                e[a, b] = 1.0
                w.note("library channel vs closed form", maxabs(c.apply(e), f(e)))
    rand = [ch.random_channel(d1, d2, rng, k) for d1, d2 in ((2, 2), (3, 3), (2, 3), (3, 2)) for k in (1, 2, 3, 4)
            if d2 * k >= d1 for _ in range(max(1, n // 16))]
    for c in lib + rand:
        j = c.choi()
        w.note("Choi: negativity", -np.linalg.eigvalsh(j).min())
        w.note("Choi: Tr_out J = I", maxabs(np.einsum("iojo->ij", j.reshape(c.d_in, c.d_out, c.d_in, c.d_out)), np.eye(c.d_in)))
        r = ginibre(rng, c.d_in, c.d_in)
        w.note("superoperator vs Kraus", maxabs((c.superoperator() @ r.reshape(-1)).reshape(c.d_out, c.d_out), c.apply(r)))
        w.note("Choi action vs Kraus", maxabs(np.einsum("iojp,ij->op", j.reshape(c.d_in, c.d_out, c.d_in, c.d_out), r), c.apply(r)))
        for back in (ch.Channel.from_choi(j, c.d_in, c.d_out), ch.Channel.from_superoperator(c.superoperator(), c.d_in, c.d_out)):
            w.note("round trip Kraus -> Choi / superoperator -> Kraus", maxabs(back.choi(), j))
    qubit = [c for c in lib + rand if c.d_in == c.d_out == 2]
    space = Space([("P", 3), ("Q", 2), ("R", 2)])
    for _ in range(n * 5):
        a, b, c = (qubit[i] for i in rng.integers(len(qubit), size=3))
        w.note("composition S(BA) = S(B) S(A)", maxabs(a.then(b).superoperator(), b.superoperator() @ a.superoperator()))
        w.note("associativity", maxabs(a.then(b).then(c).choi(), a.then(b.then(c)).choi()))
        rho = DensityMatrix.pure(random_unitary(rng, 12)[:, 0], space)
        full = sum(ref_embed(k, [3, 2, 2], [1]) @ rho.matrix @ ref_embed(k, [3, 2, 2], [1]).conj().T for k in a.kraus)
        w.note("local channel on a composite system", maxabs(rho.apply_channel(a, "Q").matrix, full))
        w.note("disjoint local channels commute", maxabs(rho.apply_channel(a, "Q").apply_channel(b, "R").matrix,
                                                         rho.apply_channel(b, "R").apply_channel(a, "Q").matrix))
        w.note("tensor product of channels", maxabs(rho.apply_channel(a, "Q").apply_channel(b, "R").matrix,
                                                    rho.apply_channel(a.tensor(b), ("Q", "R")).matrix))
    rejected = 0
    swap = np.eye(4)[[0, 2, 1, 3]]                                              # Choi matrix of the transpose map
    for bad in (lambda: ch.Channel.from_choi(swap, 2, 2), lambda: ch.Channel([0.9 * np.eye(2)]),
                lambda: ch.Channel([np.eye(2), 0.1 * X]), lambda: ch.Instrument([[np.diag([1.0, 0.0])]])):
        try:
            bad()
        except PhysicalityError:
            rejected += 1
    return {**w, "invalid maps rejected (of 4)": rejected}


def math_measurements(rng, n) -> tuple[dict, list[float]]:
    w = Worst()
    insts = [ms.pauli_measurement(a) for a in ("x", "y", "z", (0.3, -0.5, 0.8))] + [ms.trine(), ms.sic()]
    insts += [ms.weak(a, e) for a in ("x", "z") for e in (0.01, 0.5, 1.0)] + [ch.random_instrument(2, rng, k, 2) for k in (2, 3, 5)]
    insts += [ms.observable(np.diag([1.0, 1.0, -1.0])), ms.projective(list(random_unitary(rng, 3).T))]
    for inst in insts:
        d = inst.d_in
        w.note("completeness", maxabs(sum(inst.effects()), np.eye(d)))
        iso = np.concatenate([k for b in inst.branches for k in b.kraus])          # Naimark: V psi = sum |k,m> K psi
        sizes = [len(b.kraus) for b in inst.branches]
        w.note("Naimark isometry", maxabs(iso.conj().T @ iso, np.eye(d)))
        for _ in range(n):
            rho = DensityMatrix.pure(random_unitary(rng, 2 * d)[:, 0], Space([("R", 2), ("Q", d)]))
            p = inst.probabilities(rho, "Q")
            r = rho.ptrace("Q").matrix
            big = iso @ r @ iso.conj().T                                         # pointer probabilities of the dilation
            blocks = np.real(np.diag(big)).reshape(sum(sizes), d).sum(axis=1)
            edges = np.cumsum([0] + sizes)
            w.note("POVM vs Naimark dilation", maxabs(p, [blocks[a:b].sum() for a, b in zip(edges[:-1], edges[1:])]))
            w.note("probabilities sum to 1", abs(p.sum() - 1))
            avg = sum(inst.branch_state(rho, k, "Q").matrix for k in range(inst.n_outcomes))
            w.note("outcome average = non-selective channel", maxabs(avg, rho.apply_channel(inst.channel(), "Q").matrix))
            w.note("outcome average leaves the other party alone",
                   maxabs(np.einsum("ajbj->ab", avg.reshape(2, d, 2, d)), rho.ptrace("R").matrix))
    for _ in range(n):
        rho = DensityMatrix.pure(random_unitary(rng, 2)[:, 0], Space([("Q", 2)]))
        for a, b in ((insts[0], insts[2]), (insts[3], insts[8]), (insts[11], insts[1])):
            for i in range(2):
                for j in range(2):
                    direct = b.branch_state(a.branch_state(rho, i, "Q"), j, "Q").trace()
                    k, m = a.branches[i].kraus[0], b.branches[j].kraus[0]
                    w.note("sequential law", abs(direct - np.linalg.norm(m @ k @ purify(rho.matrix)) ** 2))
        z = insts[2]
        for k in range(2):
            post = z.update(rho, k, "Q")
            w.note("repeatability of projective measurements", abs(z.probabilities(post, "Q")[k] - 1))
    steering = []
    for axis in ("x", "y", "z", (0.6, 0.0, 0.8), (0.3, -0.5, 0.8)):
        for pair in (bell(), partially_entangled(math.pi / 8)):
            inst = ms.pauli_measurement(axis)
            rb = pair.ptrace("B")
            cond = [(inst.branch_state(pair, k, "A").trace(), inst.update(pair, k, "A").ptrace("B")) for k in range(2)]
            steering.append(max(trace_distance(c, rb) for _, c in cond))
            w.note("average of Bob's conditional states = rho_B", maxabs(sum(p * c.matrix for p, c in cond), rb.matrix))
    return dict(w), steering


# ====================================================================== C2
def initial_state(rng, kind: str, space: Space) -> np.ndarray:
    D = space.dim
    if kind == "haar":
        g = ginibre(rng, D, 1)
    elif kind == "bures":
        g = (np.eye(D) + random_unitary(rng, D)) @ ginibre(rng, D, D)
    elif kind == "ginibre_rank2":
        g = ginibre(rng, D, 2)
    elif kind == "max_entangled":                       # maximally entangled between Alice's side and the rest, random bases
        da = int(np.prod([d for n, d in space.items if n.startswith("A")]))
        m = np.zeros((da, D // da), dtype=complex)
        np.fill_diagonal(m, 1.0)
        g = (random_unitary(rng, da) @ m @ random_unitary(rng, D // da)).reshape(-1, 1)
    else:
        g = np.array([[1.0 + 0j]])
        for _, d in space.items:
            g = np.kron(g, ginibre(rng, d, 2))
    return g @ g.conj().T / np.linalg.norm(g) ** 2


def local_operation(rng, kind: str, d: int) -> list[list[np.ndarray]]:
    """A local operation of Alice as branches of Kraus operators (complete within rounding)."""
    if kind == "unitary":
        return [[random_unitary(rng, d)]]
    if kind == "channel":
        return [list(ch.random_channel(d, d, rng, int(rng.integers(1, 5))).kraus)]
    if kind == "instrument":
        return [list(b.kraus) for b in ch.random_instrument(d, rng, int(rng.integers(2, 4)), int(rng.integers(1, 3))).branches]
    if kind == "feedforward":                            # measure, then an operation chosen by the outcome
        first = ch.random_instrument(d, rng, 2, 1).branches
        return [[u @ k for k in b.kraus] for b in first for u in [random_unitary(rng, d)]]
    v = random_unitary(rng, d)[:, 0]                    # discard and prepare a fresh pure state
    return [[np.outer(v, np.eye(d)[i]) for i in range(d)]]


def local_dynamics(rng, space: Space):
    """Random local GKSL-type evolution of each side as exact channels: [(names, kraus)]."""
    out = []
    for side in ("A", "B"):
        names = tuple(n for n in space.names if (n.startswith("A")) == (side == "A"))
        d = int(np.prod(space.dims_of(names)))
        h = ginibre(rng, d, d)
        u = expm(-0.3j * (h + h.conj().T))
        noise = ch.random_channel(d, d, rng, 2).kraus
        out.append((names, [math.sqrt(0.9) * u] + [math.sqrt(0.1) * k @ u for k in noise]))
    return out


def evolve(rho: DensityMatrix, alice, dyn, act: bool):
    """(final state, number of maps): local dynamics after every step; Alice's operations only if ``act``."""
    n = 0
    for (on, branches), step in zip(alice, dyn):
        if act:
            rho = rho.apply_kraus([k for b in branches for k in b], on)
            n += 1
        for names, kraus in step:
            rho = rho.apply_kraus(kraus, names)
            n += 1
    return rho, n


def highprec_distance(rho0, alice, dyn, dims, names, digits) -> float:
    """The same comparison in multi-precision arithmetic; every Kraus set is first made exactly complete
    (K -> K S^{-1/2} with S = sum K^+K, here through the Cholesky factor of S)."""
    import mpmath as mp

    with mp.workdps(digits):
        def mat(a):
            return mp.matrix([[mp.mpc(z.real, z.imag) for z in row] for row in np.asarray(a, dtype=complex)])

        def complete(ks):
            s = mp.zeros(ks[0].cols)
            for k in ks:
                s += k.H * k
            inv = mp.inverse(mp.cholesky(s)).H
            return [k * inv for k in ks]

        def full(ks, on):
            axes = [names.index(x) for x in on]
            out = []
            eye = np.eye(int(np.prod(dims)))
            rest = eye.shape[0] // ks[0].rows
            from ..qhkc_ref.engine_dilation import permutation

            p = mat(permutation(dims, axes))
            for k in ks:
                big = mp.zeros(eye.shape[0])
                for i in range(k.rows):
                    for j in range(k.cols):
                        for r in range(rest):
                            big[i * rest + r, j * rest + r] = k[i, j]
                out.append(p.T * big * p)
            return out

        prep = [(full(complete([mat(k) for b in br for k in b]), on),
                 [full(complete([mat(k) for k in ks]), nm) for nm, ks in step]) for (on, br), step in zip(alice, dyn)]

        def run(act):
            r = mat(rho0)
            for op, step in prep:
                for ks in ([op] if act else []) + step:
                    new = mp.zeros(r.rows)
                    for k in ks:
                        new += k * r * k.H
                    r = new
            return r

        ib = names.index("B")
        left, db = int(np.prod(dims[:ib])), dims[ib]
        right = int(np.prod(dims[ib + 1:]))
        diff = run(True) - run(False)
        red = mp.zeros(db)
        for a in range(db):
            for b in range(db):
                red[a, b] = mp.fsum(diff[(x * db + a) * right + y, (x * db + b) * right + y] for x in range(left) for y in range(right))
        return float(mp.fsum(abs(e) for e in mp.eigh((red + red.H) / 2, eigvals_only=True)) / 2)


def series(job) -> dict:
    seed, c = job
    rng = np.random.default_rng(check_seed(seed))
    rows, records = [], {}
    for i in range(c["tests_per_seed"]):
        space = Space(c["spaces"][int(rng.integers(len(c["spaces"])))])
        kind = c["states"][i % len(c["states"])]
        rho0 = DensityMatrix(initial_state(rng, kind, space), space)
        own = [n for n in space.names if n.startswith("A")]
        length = int(rng.integers(1, c["max_length"] + 1))
        acts = [c["actions"][int(rng.integers(len(c["actions"])))] for _ in range(length)]
        alice = []
        for a in acts:
            on = tuple(own) if len(own) > 1 and rng.random() < 0.5 else (own[int(rng.integers(len(own)))],)
            alice.append((on, local_operation(rng, a, int(np.prod(space.dims_of(on))))))
        dyn = [local_dynamics(rng, space) for _ in range(length)]
        after, n_maps = evolve(rho0, alice, dyn, True)
        ref, _ = evolve(rho0, alice, dyn, False)
        d_bob = trace_distance(after.ptrace("B"), ref.ptrace("B"))
        bound = c["bound_factor"] * EPS * space.dim * n_maps
        # selective: Bob's state conditioned on the outcome of Alice's first operation, right after it
        on, branches = alice[0]
        cond = [rho0.apply_kraus(b, on) for b in branches] if len(branches) > 1 else []
        rb = rho0.ptrace("B")
        steer = max((trace_distance(x.normalized().ptrace("B"), rb) for x in cond), default=None)
        row = {"seed": seed, "index": i, "space": [list(x) for x in space.items], "state": kind, "actions": acts, "maps": n_maps,
               "d_bob": d_bob, "bound": bound, "d_joint": trace_distance(after, ref), "steering": steer, "highprec": None}
        if i < c["highprec_per_seed"]:
            row["highprec"] = highprec_distance(rho0.matrix, alice, dyn, list(space.dims), list(space.names), c["highprec_digits"])
        rows.append(row)
        tag = f"{seed}/{i}"
        records[f"{tag}/rho_initial"] = rho0.matrix
        records[f"{tag}/rho_after"] = after.matrix
        records[f"{tag}/rho_reference"] = ref.matrix
        records[f"{tag}/bob_after"] = after.ptrace("B").matrix
        for s, (_, br) in enumerate(alice):
            records[f"{tag}/alice_kraus_{s}"] = np.array([k for b in br for k in b])
    return {"rows": rows, "records": records}


def control(job) -> list[dict]:
    """Positive controls: Alice's random unitary followed by a link of strength g; distance to 'idle'."""
    kind, seed, c, factor = job
    number = ("coupling", "shared_mode", "classical", "artificial").index(kind)
    out = []
    for g in c["strengths"]:
        for i in range(c["n"]):
            rng = np.random.default_rng([check_seed(seed), number, i])     # same states and operations at every strength
            if kind == "shared_mode":
                space = Space([("A", 2), ("B", 2), ("M", 2)])
            else:
                space = Space([("A", 2), ("B", 2)])
            pair = initial_state(rng, "haar", Space.qubits("A", "B"))
            rho = pair if space.dim == 4 else np.kron(pair, np.diag([1.0, 0.0]))
            rho = DensityMatrix(rho, space)
            u = random_unitary(rng, 2)
            h = ginibre(rng, 4, 4)
            h = (h + h.conj().T) / np.linalg.norm(h + h.conj().T, 2)
            v = random_unitary(rng, 2)
            bobs = []
            for act in (True, False):
                r = rho.apply_unitary(u, "A") if act else rho
                if kind == "coupling":
                    r = r.apply_unitary(expm(-1j * g * h), ("A", "B"))
                elif kind == "shared_mode":              # A leaves a mark in the mode (strength 1), the mode acts on B (g)
                    a = destroy(1)
                    jc = np.kron(np.array([[0, 0], [1, 0]]), a)
                    r = r.apply_unitary(expm(-0.7j * (jc + jc.conj().T)), ("A", "M"))
                    r = r.apply_unitary(expm(-1j * g * np.kron(X, a + a.conj().T)), ("B", "M"))
                elif kind == "classical":                # outcome of a z measurement of A sent; Bob applies v with prob g
                    p0, p1 = np.diag([1.0, 0.0]), np.diag([0.0, 1.0])
                    r = r.apply_kraus([np.kron(p0, np.eye(2)), math.sqrt(1 - g) * np.kron(p1, np.eye(2)),
                                       math.sqrt(g) * np.kron(p1, v)], ("A", "B"))
                else:                                    # artificial map: the two qubits are exchanged with prob g
                    sw = np.eye(4)[[0, 2, 1, 3]]
                    r = r.apply_kraus([math.sqrt(1 - g) * np.eye(4), math.sqrt(g) * sw], ("A", "B"))
                bobs.append(r.ptrace("B"))
            out.append({"control": kind, "strength": g, "d_bob": trace_distance(*bobs), "bound": factor * EPS * space.dim * 3})
    return out


# ====================================================================== study
def run(cfg: dict):
    sd, m = cfg["seeds"], cfg["math"]
    rng = np.random.default_rng(check_seed(sd["math"]))
    states = math_states(rng, m["n_states"])
    chans = math_channels(rng, m["n_channels"])
    meas, steering = math_measurements(rng, m["n_states"])
    kinds = ("coupling", "shared_mode", "classical", "artificial")
    with ProcessPoolExecutor(4) as ex:
        parts = list(ex.map(series, [(s, cfg["series"]) for s in sd["series"]]))
        ctrl = [r for p in ex.map(control, [(k, sd["controls"], cfg["controls"], cfg["series"]["bound_factor"]) for k in kinds]) for r in p]
    rows = [r for p in parts for r in p["rows"]]
    records = {k: v for p in parts for k, v in p["records"].items()}
    ent = [r for r in rows if r["state"] in ("haar", "max_entangled")]
    med = {k: {g: float(np.median([r["d_bob"] for r in ctrl if r["control"] == k and r["strength"] == g]))
               for g in cfg["controls"]["strengths"]} for k in kinds}
    slope = {k: float((math.log10(v[1e-4]) - math.log10(v[1e-10])) / 6) for k, v in med.items()}
    tol = m["tol"]
    rej = chans.pop("invalid maps rejected (of 4)")
    hp = [r["highprec"] for r in rows if r["highprec"] is not None]
    summary = {"tests": len(rows), "max_d_bob": max(r["d_bob"] for r in rows), "max_ratio_to_bound": max(r["d_bob"] / r["bound"] for r in rows),
               "median_joint_entangled": float(np.median([r["d_joint"] for r in ent])),
               "median_steering_entangled": float(np.median([r["steering"] for r in ent if r["steering"] is not None])),
               "highprec_tests": len(hp), "highprec_max": max(hp),
               "float64_max_same_tests": max(r["d_bob"] for r in rows if r["highprec"] is not None),
               "control_medians": med, "control_slopes": slope}
    verdict = {
        "C1a": max(states.values()) <= tol, "C1b": max(chans.values()) <= tol and rej == 4, "C1c": max(meas.values()) <= tol,
        "C1d": min(steering) > 0.1 and meas["average of Bob's conditional states = rho_B"] <= tol,
        "C2a": all(r["d_bob"] <= r["bound"] for r in rows), "C2b": max(hp) < 1e-40,
        "C2c": summary["median_joint_entangled"] > 0.1 and summary["median_steering_entangled"] > 0.05,
        "C2d": all(abs(s - 1) <= 0.05 for s in slope.values()) and all(r["d_bob"] > r["bound"] for r in ctrl if r["strength"] >= 1e-8)}
    return {"math": {"states": states, "channels": chans, "invalid_maps_rejected": rej, "measurements": meas,
                     "steering": steering}, "summary": summary, "tests": rows, "controls": ctrl, "verdict": verdict}, records


def figures(res, arrays, out) -> None:
    fig, (a, b) = common.axes(2)
    x = np.array([r["maps"] * np.prod([d for _, d in r["space"]]) for r in res["tests"]])
    y = np.array([max(r["d_bob"], 1e-18) for r in res["tests"]])
    a.semilogy(x, y, "o", ms=3, alpha=0.35, color=common.COLORS[0], label="float64, 1200 tests")
    hp = [(xi, max(r["highprec"], 1e-60)) for xi, r in zip(x, res["tests"]) if r["highprec"] is not None]
    a.semilogy(*zip(*hp), "s", ms=4, color=common.COLORS[1], label="same tests, 50 digits")
    xs = np.array([4, x.max()])
    a.semilogy(xs, res["config"]["series"]["bound_factor"] * EPS * xs, color="#444444", lw=1.5, label="rounding bound")
    a.set(xlabel="dimension x number of maps", ylabel="trace distance of Bob's state", title="Local operations of Alice")
    a.legend(frameon=False, fontsize=8)
    for i, (k, v) in enumerate(res["summary"]["control_medians"].items()):
        b.loglog([float(g) for g in v], list(v.values()), marker=common.MARKERS[i], color=common.COLORS[i], lw=1.8, ms=5, label=k)
    b.axhline(res["config"]["series"]["bound_factor"] * EPS * 12, color="#444444", lw=1.2, ls="--", label="rounding bound")
    b.set(xlabel="strength of the A-B link", ylabel="median trace distance of Bob's state", title="Positive controls")
    b.legend(frameon=False, fontsize=8)
    fig.savefig(out / "no_signalling.png", dpi=150)


def report(res: dict) -> str:
    s = res["summary"]
    L = ["# QHKC-sim v3, этапы C1–C2: таблицы прогона", "", f"Коммит `{res['commit']}`, {res['seconds']:.0f} с.", "", "## Предсказания", ""]
    L += common.verdict_table(res["config"]["predictions"], res["verdict"])
    for title, key in (("Матрицы плотности", "states"), ("Каналы", "channels"), ("Измерения", "measurements")):
        L += ["", f"## {title}: наибольшая погрешность", "", "| Проверка | max |", "|---|---|"]
        L += [f"| {k} | {v:.1e} |" for k, v in res["math"][key].items()]
    L += ["", f"Заведомо неверных карт отвергнуто: {res['math']['invalid_maps_rejected']} из 4. "
          f"Расстояние условного состояния Боба до безусловного: {min(res['math']['steering']):.3f}…{max(res['math']['steering']):.3f}.",
          "", "## Серия no-signalling", "", "| Величина | Значение |", "|---|---|"]
    L += [f"| {k} | {v:.3g} |" for k, v in s.items() if not isinstance(v, dict)]
    L += ["", "| Пространство | тестов | max D(ρ_B) | медиана D(ρ_AB) |", "|---|---|---|---|"]
    by: dict = {}
    for r in res["tests"]:
        by.setdefault("⊗".join(f"{n}:{d}" for n, d in r["space"]), []).append(r)
    L += [f"| {k} | {len(v)} | {max(r['d_bob'] for r in v):.1e} | {np.median([r['d_joint'] for r in v]):.2f} |" for k, v in sorted(by.items())]
    g = res["config"]["controls"]["strengths"]
    L += ["", "## Положительные контроли: медиана D(ρ_B)", "", "| Связь | " + " | ".join(f"{x:g}" for x in g) + " | наклон |", "|" + "---|" * (len(g) + 2)]
    L += [f"| {k} | " + " | ".join(f"{x:.1e}" for x in v.values()) + f" | {s['control_slopes'][k]:.3f} |" for k, v in s["control_medians"].items()]
    return "\n".join(L + ["", "![no-signalling](no_signalling.png)", ""])


if __name__ == "__main__":
    common.study_main(__doc__, run, report, figures)
