"""Stage S6 of QHKC-sim v2: one-way export of simulator output and Vectron analysis (exploratory).

    python -m holo_quant.qhkc_sim.studies.s6_vectron --config configs/qhkc_sim_s6.json
        --out reports/QHKC_sim_S6

1. The simulator (standard QM) produces keyed pair streams (as in S3 E6) and time series; each is
   written as an export package (``qhkc_sim.export``): Bob's records, Alice's hidden records and
   the truth labels in separate groups, with checksums.
2. The analysis reads the packages FROM DISK, Bob's group only, and decodes the key with a
   holographic memory built from Vectron's HoloEngine (phase-only binding, ``holographic.vectron``):
   cell vectors v[beta, p] = bind(B_beta, P_p), key holograms H_k = sum K_k(p) v[beta, p], record
   R = sum of Bob's outcomes in each cell times v, score = <R, H_1 - H_0> / D. The v1 matched filter
   is computed on the same records for comparison. Truth labels are read only after scoring.
3. The exact slot laws are recomputed after the analysis and compared bit for bit with those
   computed before the export: Vectron cannot change the physics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

from ...holographic.vectron import VectronHoloEngine
from ..bridge import BASES, auc_summary, holm, key_protocol, keyed_series
from ..export import make_package, read_package, write_package
from ..interaction import exchange
from ..models import StandardQM
from ..sampling import stream
from . import s3_alice_bob as s3

ROOT = s3.ROOT


def load_config(path) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    for s in cfg["seeds"]:
        if s in s3.RESERVED_SEEDS or not 5101 <= s <= 5199:
            raise ValueError(f"seed {s} is outside the QHKC exploratory range 5101-5199")
    cfg["_catalog"] = s3.load_config(ROOT / cfg["catalog_config"])
    return cfg


def _cond_name(c: dict) -> str:
    return f"{c['state']}__{c['plus']}_vs_{c['minus']}" + (f"__coupling_{c['coupling']}" if "coupling" in c else "")


def slot_laws(cfg: dict, cond: dict) -> tuple[dict, object]:
    cat = cfg["_catalog"]
    acts = s3.alice_actions(cat)
    couplings = [exchange(cat["e5"]["exchange_j"], "A", "B", cond["coupling"])] if "coupling" in cond else []
    scen = s3.base_scenario(cat, s3.pair_state(cat, cond["state"]), "noisy", couplings=couplings)
    return {k: s3._slot_laws(cat, scen, acts[cond[k]], cat["e6"]["t_bob"]) for k in ("plus", "minus")}, scen


def laws_fingerprint(laws: dict) -> str:
    h = hashlib.sha256()
    for k in ("plus", "minus"):
        for law in laws[k]:
            h.update(repr(law.records).encode())
            h.update(np.ascontiguousarray(law.p).tobytes())
    return h.hexdigest()


# --------------------------------------------------------------------------- export
def export_streams(cfg: dict, out: Path) -> tuple[list[Path], dict]:
    cat = cfg["_catalog"]
    e6 = cat["e6"]
    protocol = key_protocol(cat["key_seed"], e6["key_length"], e6["n_slots"])
    n = cfg["n_series_per_symbol"]
    paths, fingerprints = [], {}
    for cond in cfg["conditions"]:
        name = _cond_name(cond)
        laws, scen = slot_laws(cfg, cond)
        fingerprints[name] = laws_fingerprint(laws)
        for seed in cfg["seeds"]:
            symbols = stream(seed, "order", name).permutation(np.repeat([0, 1], n))
            rb, rs = stream(seed, "bob", name), stream(seed, "source", name)
            slot, basis, outcome, action, index = [], [], [], [], []
            for y in symbols:
                v, audit = keyed_series(laws, protocol.keys, int(y), e6["n_slots"], rb, rs, sampler="joint_v1")
                slot.append(v.slot)
                basis.append(v.basis)
                outcome.append(v.outcome)
                action.append((audit["action"] == "plus").astype(np.uint8))
                index.append(audit["index"].astype(np.int32))
            pkg = make_package({"bob/slot": np.array(slot, dtype=np.int32), "bob/basis": np.array(basis, dtype=np.uint8),
                                "bob/outcome": np.array(outcome, dtype=np.int8),
                                "alice_hidden/action_plus": np.array(action), "alice_hidden/joint_index": np.array(index),
                                "truth/symbol": symbols.astype(np.uint8)},
                               {"kind": "keyed_pair_stream", "condition": cond, "seed": seed,
                                "model": StandardQM().describe(), "scenario": scen.label,
                                "nonlocal_elements": scen.nonlocal_elements(), "basis_catalog": list(BASES),
                                "keys": protocol.keys.describe(), "t_bob": e6["t_bob"]})
            paths.append(write_package(pkg, out / "packages" / f"{name}__s{seed}"))
    return paths, fingerprints


def export_series(cfg: dict, out: Path) -> Path:
    cat = cfg["_catalog"]
    se = cfg["series_export"]
    acts = s3.alice_actions(cat)
    scen = s3.base_scenario(cat, s3.pair_state(cat, se["state"]), se["setting"])
    study = s3._study(cat, scen, {n: acts[n] for n in se["actions"]})
    arrays = {"series/times": np.array(study.times)}
    for n in se["actions"]:
        states = [study.describe_state(s) for s in study.snapshots(n)]
        arrays[f"series/{n}__bob_bloch"] = np.array([s["bob_bloch"] for s in states])
        arrays[f"series/{n}__alice_bloch"] = np.array([s["alice_bloch"] for s in states])
        arrays[f"series/{n}__correlation_tensor"] = np.array([s["correlation_tensor"] for s in states])
        arrays[f"series/{n}__chsh_max"] = np.array([s["chsh_max"] for s in states])
    pkg = make_package(arrays, {"kind": "time_series", "state": se["state"], "setting": se["setting"],
                                "model": StandardQM().describe(), "actions": se["actions"]})
    return write_package(pkg, out / "packages" / "series_phi_plus_noisy")


# --------------------------------------------------------------------------- Vectron analysis (reads files only)
class VectronKeyDecoder:
    """Phase-only (Vectron) holographic memory of the two agreed keys; input = Bob's arrays only."""

    def __init__(self, keys, n_bases: int, dimension: int, codebook_seed: int) -> None:
        g = np.random.Generator(np.random.PCG64(np.random.SeedSequence(codebook_seed, spawn_key=(6,))))
        L = keys.length
        b_vec = g.standard_normal((n_bases, dimension))
        p_vec = g.standard_normal((L, dimension))
        eng = VectronHoloEngine
        self.cells = np.stack([eng.bind(b_vec[b], p_vec[p]) for b in range(n_bases) for p in range(L)])  # (nb*L, D)
        k = np.stack([np.tile(keys.chips(s).astype(float), n_bases) for s in (0, 1)])                    # (2, nb*L)
        self.holograms = k @ self.cells
        self.dimension, self.L, self.nb = dimension, L, n_bases

    def scores(self, basis: np.ndarray, slot: np.ndarray, outcome: np.ndarray) -> np.ndarray:
        cells = basis.astype(np.int64) * self.L + (slot % self.L)
        counts = np.stack([np.bincount(c, weights=o.astype(float), minlength=self.nb * self.L)
                           for c, o in zip(cells, outcome)])
        r = counts @ self.cells
        s = r @ self.holograms.T / self.dimension
        return s[:, 1] - s[:, 0]


def matched_filter(keys, slot: np.ndarray, outcome: np.ndarray) -> np.ndarray:
    k1 = keys.chips(1)[slot % keys.length]
    k0 = keys.chips(0)[slot % keys.length]
    return np.mean(outcome * (k1 - k0), axis=1)


def analyse(cfg: dict, paths: list[Path]) -> dict:
    cat = cfg["_catalog"]
    e6 = cat["e6"]
    protocol = key_protocol(cat["key_seed"], e6["key_length"], e6["n_slots"])
    v = cfg["vectron"]
    dec = VectronKeyDecoder(protocol.keys, len(BASES), v["dimension"], v["codebook_seed"])
    per_cond: dict = {}
    checks = []
    for path in paths:
        bob = read_package(path, groups=("bob",))
        checks.append(set(k.split("/")[0] for k in bob["arrays"]) == {"bob"})
        a = bob["arrays"]
        vs = dec.scores(a["bob/basis"], a["bob/slot"], a["bob/outcome"])
        mf = matched_filter(protocol.keys, a["bob/slot"], a["bob/outcome"])
        truth = read_package(path, groups=("truth",))["arrays"]["truth/symbol"]          # read after scoring
        name = json.dumps(bob["manifest"]["meta"]["condition"], sort_keys=True)
        d = per_cond.setdefault(name, {"condition": bob["manifest"]["meta"]["condition"], "vectron": [], "mf": [], "y": [],
                                       "per_seed": []})
        d["vectron"].extend(vs.tolist())
        d["mf"].extend(mf.tolist())
        d["y"].extend(truth.astype(int).tolist())
        d["per_seed"].append({"seed": bob["manifest"]["meta"]["seed"], "vectron": auc_summary(vs, truth)["auc"],
                              "mf": auc_summary(mf, truth)["auc"]})
    out = {}
    for name, d in per_cond.items():
        y = np.array(d["y"])
        out[_cond_name(d["condition"])] = {
            "condition": d["condition"], "positive_control": bool(d["condition"].get("positive_control")),
            "vectron": auc_summary(np.array(d["vectron"]), y, cfg["tost_delta"]),
            "mf": auc_summary(np.array(d["mf"]), y, cfg["tost_delta"]), "per_seed": d["per_seed"],
            "score_correlation": float(np.corrcoef(d["vectron"], d["mf"])[0, 1])}
    return {"conditions": out, "bob_only_reads": all(checks), "n_packages": len(paths)}


# --------------------------------------------------------------------------- predictions, report, CLI
def evaluate(cfg: dict, R: dict) -> list[dict]:
    out = []

    def add(pid, passed, values):
        spec = next(p for p in cfg["predictions"] if p["id"] == pid)
        out.append({"id": pid, "statement": spec["statement"], "passed": bool(passed), "values": values})

    add("V1", R["roundtrip_ok"] and R["analysis"]["bob_only_reads"],
        {"packages": R["analysis"]["n_packages"] + 1, "roundtrip_ok": R["roundtrip_ok"],
         "bob_only_reads": R["analysis"]["bob_only_reads"]})
    add("V2", R["fingerprints_before"] == R["fingerprints_after"], {"identical": R["fingerprints_before"] == R["fingerprints_after"]})
    C = R["analysis"]["conditions"]
    loc = [v for v in C.values() if not v["positive_control"]]
    pos = [v for v in C.values() if v["positive_control"]]
    p_holm = holm([v["vectron"]["p_two_sided"] for v in loc])
    add("V3", all(v["vectron"]["chance_equivalent"] for v in loc) and float(np.min(p_holm)) > 0.05
        and all(abs(v["vectron"]["auc"] - 0.5) > 0.2 for v in pos),
        {"local_auc": [v["vectron"]["auc"] for v in loc], "local_min_holm_p": float(np.min(p_holm)),
         "positive_auc": [v["vectron"]["auc"] for v in pos]})
    diff = max(abs(v["vectron"]["auc"] - v["mf"]["auc"]) for v in C.values())
    add("V4", diff <= 0.03, {"max_abs_auc_difference": diff})
    return out


def report_markdown(R: dict, preds: list[dict], meta: dict) -> str:
    L = ["# QHKC-sim S6 — экспорт и анализ Vectron (исследовательский прогон)", "",
         f"Конфигурация `{meta['config']}` (sha256 `{meta['config_sha256'][:16]}…`), коммит `{meta['git_commit']}`, "
         f"время {meta['elapsed_s']:.0f} с.", "", "## Предсказания", "", "| ID | Итог | Значения |", "|---|---|---|"]
    for p in preds:
        L.append(f"| {p['id']} | {'подтверждено' if p['passed'] else '**не подтверждено**'} | "
                 + "; ".join(f"{k} = {v}" for k, v in p["values"].items()) + " |")
    L += ["", "## AUC по условиям (5 seeds, 2000 серий)", "",
          "| условие | AUC Vectron | AUC MF | корреляция оценок | TOST ±0.05 (Vectron) |", "|---|---|---|---|---|"]
    for k, v in R["analysis"]["conditions"].items():
        L.append(f"| {k} | {v['vectron']['auc']:.4f} | {v['mf']['auc']:.4f} | {v['score_correlation']:.4f} | "
                 f"{'да' if v['vectron']['chance_equivalent'] else 'нет'} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/qhkc_sim_s6.json")
    ap.add_argument("--out", default="reports/QHKC_sim_S6")
    args = ap.parse_args(argv)
    cfg_path = Path(args.config)
    cfg = load_config(cfg_path)
    out = Path(args.out)
    if (out / "s6_results.json").exists() or (out / "packages").exists():
        print(f"refusing to overwrite existing results in {out}", file=sys.stderr)
        return 2
    t0 = time.time()
    paths, before = export_streams(cfg, out)
    series = export_series(cfg, out)
    roundtrip = all(set(read_package(p)["arrays"]) for p in paths + [series])
    analysis = analyse(cfg, paths)
    after = {_cond_name(c): laws_fingerprint(slot_laws(cfg, c)[0]) for c in cfg["conditions"]}
    R = {"fingerprints_before": before, "fingerprints_after": after, "roundtrip_ok": bool(roundtrip), "analysis": analysis,
         "packages": [p.relative_to(out).as_posix() for p in paths + [series]]}
    preds = evaluate(cfg, R)
    meta = {"config": str(cfg_path).replace("\\", "/"), "config_sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
            "git_commit": s3._git_commit(), "elapsed_s": time.time() - t0, "python": sys.version.split()[0],
            "numpy": np.__version__, "platform": platform.platform()}
    (out / "s6_results.json").write_text(json.dumps(s3._jsonable({"meta": meta, "predictions": preds, "results": R}),
                                                    indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    (out / "s6_report.md").write_text(report_markdown(R, preds, meta), encoding="utf-8", newline="\n")
    for p in preds:
        print(f"{p['id']}: {'PASS' if p['passed'] else 'FAIL'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
