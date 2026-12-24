"""Neutral scenario format (qhkc_ref/scenario/v1).

A scenario is a JSON-serialisable dict. Every operator is an EXPLICIT complex matrix in the
computational basis of the subsystems it acts on (``on``, in the order given); no engine is allowed to
substitute a library operator (e.g. QuTiP's ``sigmam`` is |1><0|, the opposite of the |0> = ground
convention used here). Conventions fixed by this format:

* subsystems: ordered list [name, dim]; the first is the most significant tensor factor;
* time evolution (hbar = 1):  d rho/dt = -i[H(t), rho] + sum_k g_k(t) (L rho L^+ - 1/2 {L^+L, rho}),
  H(t) = sum_j c_j(t) O_j;
* coefficients: {"const": v} | {"window": [t0, t1, v]} (v on [t0, t1), 0 elsewhere) |
  {"cosine": [t0, t1, a]} (a sin^2(pi (t - t0)/(t1 - t0)) on [t0, t1), 0 elsewhere; Hamiltonian only);
* events: instantaneous at ``time``; ``branches`` = list of outcomes, each a list of Kraus matrices
  (one branch = a channel / unitary, several = an instrument); the state reported at an output time t
  includes every event with time <= t; simultaneous events are applied in list order;
* outcome histories are keyed "label:k|label:k|..." over the multi-outcome events, in time order;
* ``process`` (optional): interventions on ``system`` at slots[0..K-1], output at slots[K]; an
  intervention at a slot is applied BEFORE scenario events at the same time (the format forbids such
  coincidences anyway); scenario events are non-selective inside a process.
"""
from __future__ import annotations

import json
from math import prod

import numpy as np

FORMAT = "qhkc_ref/scenario/v1"
COMPLETENESS_ATOL = 1e-9
TIME_RESOLUTION = 1e-9          # distinct instants must differ by more than this


class SpecError(ValueError):
    """The scenario does not satisfy the neutral format."""


# ---------------------------------------------------------------------- codec
def enc(a) -> dict:
    a = np.asarray(a, dtype=complex)
    return {"shape": list(a.shape), "re": a.real.ravel().tolist(), "im": a.imag.ravel().tolist()}


def dec(o: dict) -> np.ndarray:
    return (np.asarray(o["re"], dtype=float) + 1j * np.asarray(o["im"], dtype=float)).reshape(o["shape"])


def dumps(spec: dict) -> str:
    return json.dumps(spec, indent=1, sort_keys=True)


# ---------------------------------------------------------------------- coefficients
def coef_value(c: dict, t: float) -> float:
    if "const" in c:
        return float(c["const"])
    if "window" in c:
        t0, t1, v = c["window"]
        return float(v) if t0 <= t < t1 else 0.0
    if "cosine" in c:
        t0, t1, a = c["cosine"]
        if not t0 <= t < t1:
            return 0.0
        return float(a) * float(np.sin(np.pi * (t - t0) / (t1 - t0)) ** 2)
    raise SpecError(f"unknown coefficient {c}")


def coef_breakpoints(c: dict) -> tuple[float, ...]:
    for key in ("window", "cosine"):
        if key in c:
            return (float(c[key][0]), float(c[key][1]))
    return ()


def coef_smooth(c: dict) -> bool:
    return "cosine" in c


def coef_active(c: dict, a: float, b: float) -> bool:
    """May the coefficient be non-zero somewhere in [a, b)?"""
    if "const" in c:
        return float(c["const"]) != 0.0
    key = "window" if "window" in c else "cosine"
    t0, t1, v = c[key]
    return float(v) != 0.0 and t0 < b and a < t1


# ---------------------------------------------------------------------- accessors
def names(spec: dict) -> list[str]:
    return [s[0] for s in spec["subsystems"]]


def dims(spec: dict) -> list[int]:
    return [int(s[1]) for s in spec["subsystems"]]


def dim_of(spec: dict, on) -> int:
    d = dict((s[0], int(s[1])) for s in spec["subsystems"])
    return prod(d[n] for n in on)


def initial_matrix(spec: dict) -> np.ndarray:
    ini = spec["initial"]
    if ini["kind"] == "ket":
        v = dec(ini["data"]).reshape(-1)
        return np.outer(v, v.conj())
    return dec(ini["data"])


def breakpoints(spec: dict) -> list[float]:
    bps = set()
    for term in list(spec.get("hamiltonian", [])) + list(spec.get("dissipators", [])):
        bps.update(coef_breakpoints(term["coef"]))
    return sorted(bps)


def timeline(spec: dict, extra=()) -> list[float]:
    """Output times, event times, coefficient breakpoints (and ``extra``) within the output range."""
    times = [float(t) for t in spec["times"]]
    t0, t1 = times[0], times[-1]
    pts = set(times) | {float(e["time"]) for e in spec.get("events", [])} | set(float(x) for x in extra)
    pts |= {b for b in breakpoints(spec) if t0 < b < t1}
    return sorted(p for p in pts if t0 <= p <= t1)


def tolerance_class(spec: dict) -> str:
    terms = list(spec.get("hamiltonian", [])) + list(spec.get("dissipators", []))
    if any(coef_smooth(t["coef"]) for t in terms):
        return "smooth"
    if terms:
        return "ode"
    return "exact"


def history_key(items) -> str:
    """items: iterable of (label, outcome index) in time order."""
    return "|".join(f"{lab}:{k}" for lab, k in items)


# ---------------------------------------------------------------------- validation
def _check_on(spec: dict, on, what: str) -> None:
    ns = names(spec)
    if not on or len(set(on)) != len(on) or any(n not in ns for n in on):
        raise SpecError(f"{what}: bad subsystem list {on}")


def _check_op(spec: dict, op, on, what: str) -> np.ndarray:
    _check_on(spec, on, what)
    m = dec(op)
    d = dim_of(spec, on)
    if m.shape != (d, d):
        raise SpecError(f"{what}: shape {m.shape} does not fit {on} (dim {d})")
    return m


def _in_global_order(spec: dict, subset) -> bool:
    idx = [names(spec).index(n) for n in subset]
    return idx == sorted(idx)


def validate(spec: dict) -> dict:
    if spec.get("format") != FORMAT:
        raise SpecError(f"format must be {FORMAT}")
    ns = names(spec)
    if len(set(ns)) != len(ns) or any(int(s[1]) < 1 for s in spec["subsystems"]):
        raise SpecError("subsystems must have unique names and positive dimensions")
    d = prod(dims(spec))
    rho = initial_matrix(spec)
    if rho.shape != (d, d):
        raise SpecError("initial state does not fit the subsystems")
    if abs(np.trace(rho) - 1) > 1e-10 or np.max(np.abs(rho - rho.conj().T)) > 1e-12 \
            or np.linalg.eigvalsh(0.5 * (rho + rho.conj().T)).min() < -1e-12:
        raise SpecError("initial state is not a density matrix")
    times = [float(t) for t in spec["times"]]
    if any(b < a for a, b in zip(times[:-1], times[1:])):
        raise SpecError("times must be non-decreasing")
    for i, term in enumerate(spec.get("hamiltonian", [])):
        m = _check_op(spec, term["op"], term["on"], f"hamiltonian[{i}]")
        if np.max(np.abs(m - m.conj().T)) > 1e-12:
            raise SpecError(f"hamiltonian[{i}] is not Hermitian")
        coef_value(term["coef"], times[0])
    for i, term in enumerate(spec.get("dissipators", [])):
        _check_op(spec, term["op"], term["on"], f"dissipator[{i}]")
        if coef_smooth(term["coef"]):
            raise SpecError("dissipator rates must be constant or windows")
        v = term["coef"].get("const", term["coef"].get("window", [0, 0, 0])[-1])
        if float(v) < 0:
            raise SpecError("GKSL rates must be non-negative")
    labels = set()
    for i, ev in enumerate(spec.get("events", [])):
        if ev["label"] in labels:
            raise SpecError(f"duplicate event label {ev['label']}")
        labels.add(ev["label"])
        if not times[0] <= float(ev["time"]) <= times[-1]:
            raise SpecError(f"event {ev['label']} outside the time range")
        total = 0
        for b in ev["branches"]:
            if not b:
                raise SpecError(f"event {ev['label']}: empty branch")
            for k in b:
                m = _check_op(spec, k, ev["on"], f"event {ev['label']}")
                total = total + m.conj().T @ m
        err = np.max(np.abs(total - np.eye(dim_of(spec, ev["on"]))))
        if err > COMPLETENESS_ATOL:
            raise SpecError(f"event {ev['label']}: effects do not sum to I (error {err:.2e})")
    pts = timeline(spec, extra=(spec.get("process") or {}).get("slots", ()))
    if any(b - a < TIME_RESOLUTION for a, b in zip(pts[:-1], pts[1:])):
        raise SpecError("two time points closer than the time resolution (rounding of a common instant?)")
    obs = spec.get("observe", {})
    for sub in obs.get("reduced", []) + obs.get("conditional_reduced", []):
        _check_on(spec, sub, "observe.reduced")
        if not _in_global_order(spec, sub):
            raise SpecError(f"observe: subset {sub} must follow the global subsystem order")
    for pair in obs.get("pairs", []):
        _check_on(spec, pair, "observe.pairs")
        if dim_of(spec, pair) != 4 or not _in_global_order(spec, pair):
            raise SpecError(f"observe.pairs: {pair} must be two qubits in global order")
    for j in obs.get("joint", []):
        if not _in_global_order(spec, j["on_a"] + j["on_b"]):
            raise SpecError(f"joint {j['name']}: subsystems must follow the global order")
        for key, on in (("effects_a", j["on_a"]), ("effects_b", j["on_b"])):
            s = sum(_check_op(spec, e, on, f"joint {j['name']}") for e in j[key])
            if np.max(np.abs(s - np.eye(dim_of(spec, on)))) > COMPLETENESS_ATOL:
                raise SpecError(f"joint {j['name']}: {key} do not sum to I")
    proc = spec.get("process")
    if proc:
        slots = [float(t) for t in proc["slots"]]
        if any(b <= a for a, b in zip(slots[:-1], slots[1:])) or len(slots) < 2:
            raise SpecError("process slots must be strictly increasing (at least 2)")
        if proc["system"] not in ns:
            raise SpecError("process system unknown")
        for ev in spec.get("events", []):
            if float(ev["time"]) < slots[0] or any(abs(float(ev["time"]) - s) < 1e-12 for s in slots):
                raise SpecError(f"event {ev['label']} before or at a process slot")
    return spec


def load(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return validate(json.load(f))


__all__ = ["FORMAT", "SpecError", "enc", "dec", "dumps", "coef_value", "coef_breakpoints", "coef_smooth",
           "coef_active", "names", "dims", "dim_of", "initial_matrix", "breakpoints", "timeline",
           "tolerance_class", "history_key", "validate", "load"]
