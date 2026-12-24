"""Engine-agnostic comparison of results (dicts produced by the engines' ``run`` / ``process_outputs``).

Quantity kinds and tolerances (fixed in the configuration BEFORE the runs; class = spec.tolerance_class):
* linear quantities (states, reduced states, Bloch vectors, correlation matrix, joint distributions,
  branch probabilities)                                             : tol[class]
* conditional states of a branch with probability p                 : tol[class] / p (p > 1e-6 only)
* concurrence, CHSH (square roots of eigenvalues)                    : sqrt(tol[class])
* mutual information (x log x near zero eigenvalues)                 : tol_entropy[class]
"""
from __future__ import annotations

from itertools import combinations

import numpy as np

P_MIN = 1e-6


def _maxabs(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return float("inf")
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def kind_of(name: str) -> str:
    if name.startswith(("concurrence", "chsh")):
        return "sqrt"
    if name.startswith("mi:"):
        return "entropy"
    return "linear"


def tolerance(kind: str, cls: str, tol: dict, p: float = 1.0) -> float:
    if kind == "conditional":
        return tol["linear"][cls] / p
    if kind == "sqrt":
        return float(np.sqrt(tol["linear"][cls]))
    if kind == "entropy":
        return tol["entropy"][cls]
    return tol["linear"][cls]


def compare_states(s1: dict, s2: dict, cls: str, tol: dict) -> list[tuple[str, str, float, float]]:
    """[(quantity, kind, difference, tolerance)] for one time point of two engines."""
    out = [("rho", "linear", _maxabs(s1["rho"], s2["rho"]), tolerance("linear", cls, tol))]
    for sub in s1["reduced"]:
        out.append((f"reduced:{sub}", "linear", _maxabs(s1["reduced"][sub], s2["reduced"][sub]),
                    tolerance("linear", cls, tol)))
    for m in s1["metrics"]:
        k = kind_of(m)
        out.append((m, k, _maxabs(s1["metrics"][m], s2["metrics"][m]), tolerance(k, cls, tol)))
    for j in s1["joint"]:
        out.append((f"joint:{j}", "linear", _maxabs(s1["joint"][j], s2["joint"][j]), tolerance("linear", cls, tol)))
    for key in sorted(set(s1["branches"]) | set(s2["branches"])):
        b1, b2 = s1["branches"].get(key), s2["branches"].get(key)
        p1, p2 = (b1 or {"p": 0.0})["p"], (b2 or {"p": 0.0})["p"]
        out.append((f"branch_p:{key}", "linear", abs(p1 - p2), tolerance("linear", cls, tol)))
        if b1 and b2 and min(p1, p2) > P_MIN:
            for sub in b1["reduced"]:
                out.append((f"branch_state:{key}:{sub}", "conditional", _maxabs(b1["reduced"][sub], b2["reduced"][sub]),
                            tolerance("conditional", cls, tol, min(p1, p2))))
    return out


def family(quantity: str) -> str:
    """Report family of a quantity (branch histories collapsed)."""
    if quantity.startswith("branch_p:"):
        return "branch probabilities"
    if quantity.startswith("branch_state:"):
        return "conditional states"
    return quantity.split(":")[0]


def compare_runs(results: dict[str, dict], cls: str, tol: dict) -> dict:
    """All pairs of engines, all times. Returns per pair and per family the worst difference relative to
    its tolerance (ratio <= 1 passes) and the list of failures."""
    summary, failures = {}, []
    for e1, e2 in combinations(results, 2):
        r1, r2 = results[e1], results[e2]
        assert r1["times"] == r2["times"]
        fam: dict[str, dict] = {}
        for i, t in enumerate(r1["times"]):
            for q, kind, diff, tl in compare_states(r1["states"][i], r2["states"][i], cls, tol):
                f = fam.setdefault(family(q), {"max_diff": 0.0, "max_ratio": 0.0, "tolerance": tl, "where": None})
                if diff / tl > f["max_ratio"] or f["where"] is None:
                    f.update(max_ratio=diff / tl, where=[q, t], tolerance=tl)
                f["max_diff"] = max(f["max_diff"], diff)
                if not diff <= tl:
                    failures.append({"pair": f"{e1} vs {e2}", "quantity": q, "time": t, "diff": diff, "tol": tl})
        summary[f"{e1} vs {e2}"] = fam
    return {"class": cls, "families": summary, "failures": failures}


def branch_consistency(result: dict) -> float:
    """max over times and subsets of |sum_h p_h rho_h - rho| (conditional vs unconditional states)."""
    worst = 0.0
    for s in result["states"]:
        if not s["branches"]:
            continue
        subs = next(iter(s["branches"].values()))["reduced"]
        for sub in subs:
            if sub not in s["reduced"]:
                continue
            avg = sum(b["p"] * b["reduced"][sub] for b in s["branches"].values())
            worst = max(worst, _maxabs(avg, s["reduced"][sub]))
    return worst


def trace_distance(a, b) -> float:
    d = np.asarray(a) - np.asarray(b)
    return float(0.5 * np.sum(np.abs(np.linalg.eigvalsh(0.5 * (d + d.conj().T)))))


def party_law(state: dict, labels: dict[str, str], party: str) -> dict[str, float]:
    """Marginal law of one party's outcomes from the branches of one time point (labels: event -> party)."""
    law: dict[str, float] = {}
    for key, b in state["branches"].items():
        own = "|".join(x for x in key.split("|") if x and labels[x.rsplit(":", 1)[0]] == party)
        law[own] = law.get(own, 0.0) + b["p"]
    return law


def law_distance(l1: dict, l2: dict) -> float:
    return 0.5 * sum(abs(l1.get(k, 0.0) - l2.get(k, 0.0)) for k in set(l1) | set(l2))
