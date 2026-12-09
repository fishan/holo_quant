"""Audit part B (2026-12): checks before publishing the audit branch (exploratory).

    python -m holo_quant.qhkc_sim.studies.audit_b --config configs/qhkc_sim_audit_b.json
        --out reports/QHKC_sim_audit/part_b

B1  POST HOC (no prediction; reported separately from AU7, which stays NOT confirmed): in every
    S3-E6 condition of the AU7 rerun, are Bob's records identical to those of a run in which
    Alice's chips are all the same?
B2  disclosure audit of the AU6 packages as they are ON DISK: names, structure, order, metadata
B3  Bob's record generator at the level of DISTRIBUTIONS: all-"plus" vs all-"minus" runs with
    INDEPENDENT randomness (homogeneity tests, comparison with the exact marginal), and whether
    Bob's records depend on the source stream (the variable that carries Alice's record)
B4  S6 rerun with split packages (format v3): the public directory holds only Bob's data
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats as _st

from ..bridge import BASES, auc_summary, holm, key_protocol, keyed_series
from ..export import make_package, read_package, write_split_package
from ..models import StandardQM
from ..sampling import stream
from . import audit, s3_alice_bob as s3, s6_vectron as s6

ROOT = s3.ROOT
HIDDEN_KEYS = ("seed", "condition", "positive_control", "nonlocal_elements", "hidden_meta", "plus", "minus")


def load_config(path) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    for s in cfg["seeds"]:
        if s in s3.RESERVED_SEEDS or not 5101 <= s <= 5199:
            raise ValueError(f"seed {s} is outside the QHKC exploratory range 5101-5199")
    base = audit.load_config(ROOT / cfg["audit_config"])
    cfg["_s3"], cfg["_s6"], cfg["_audit"] = base["_s3"], base["_s6"], base
    return cfg


class ConstantKeys:
    """Key stub: every chip = sign (all slots get the same Alice action)."""

    def __init__(self, length: int, sign: int) -> None:
        self.length, self.sign = length, sign

    def chips(self, symbol: int) -> np.ndarray:
        return np.full(self.length, self.sign, dtype=int)


# =========================================================================== B1 (post hoc)
def b1(cfg: dict) -> dict:
    c3 = cfg["_s3"]
    e6 = c3["e6"]
    keys = key_protocol(c3["key_seed"], e6["key_length"], e6["n_slots"]).keys
    seeds = cfg["_audit"]["seeds_e6_rerun"]
    conds = audit._all_conditions(cfg)
    out = {}
    for sname in e6["states"]:
        for cname in e6["conditions"]:
            laws, positive, records = conds[f"E6/{sname}/{cname}"]
            tag = (sname, cname)
            same, total = 0, 0
            for seed in seeds:
                sym = stream(seed, "order", *tag).permutation(np.repeat([0, 1], e6["n_series_per_symbol"]))
                g_true = (stream(seed, "bob", *tag), stream(seed, "source", *tag))
                g_zero = (stream(seed, "bob", *tag), stream(seed, "source", *tag))
                for y in sym:
                    a, _ = keyed_series(laws, keys, int(y), e6["n_slots"], *g_true, sampler="bob_first")
                    b, _ = keyed_series(laws, keys, 0, e6["n_slots"], *g_zero, sampler="bob_first")
                    total += 1
                    same += bool(np.array_equal(a.outcome, b.outcome) and np.array_equal(a.basis, b.basis))
            out[f"{sname}/{cname}"] = {"positive_control": positive, "alice_records": records,
                                       "exact_bob_tv": max(abs(laws["plus"][b].bob_plus() - laws["minus"][b].bob_plus())
                                                           for b in range(3)),
                                       "series_identical_to_constant_alice": same, "series": total}
    return {"post_hoc": True, "conditions": out}


# =========================================================================== B2 / disclosure audit of a directory
def disclosure(directory: Path) -> dict:
    """What a Bob-side analyst with FILE access to ``directory`` can see."""
    files = sorted(directory.glob("*.json"))
    names_opaque = all(re.fullmatch(r"pkg_\d{2}", f.stem) for f in files)
    metas, shapes, raw_hidden_meta, raw_hidden_arrays, npz_hidden, hidden_words = set(), set(), 0, 0, 0, set()
    api = []
    for f in files:
        raw = json.loads(f.read_text(encoding="utf-8"))
        metas.add(json.dumps(raw.get("meta"), sort_keys=True))
        raw_hidden_meta += "hidden_meta" in raw
        raw_hidden_arrays += any(k.split("/")[0] not in ("bob", "series") for k in raw["arrays"])
        with np.load(f.with_suffix(".npz"), allow_pickle=False) as z:
            npz_hidden += any(not k.startswith(("bob__", "series__")) for k in z.files)
            shapes.add(tuple(sorted((k, z[k].shape, str(z[k].dtype)) for k in z.files if k.startswith("bob__"))))
        text = json.dumps({k: v for k, v in raw.items() if k != "hidden_meta"})
        hidden_words |= {w for w in HIDDEN_KEYS if f'"{w}"' in text}
        r = read_package(f, groups=("bob",))
        api.append({"hidden_meta": "hidden_meta" in r["manifest"],
                    "non_bob_array_entries": [k for k in r["manifest"]["arrays"] if not k.startswith("bob/")]})
    return {"directory": directory.as_posix(), "packages": len(files), "names_opaque": names_opaque,
            "distinct_public_meta": len(metas), "distinct_bob_structures": len(shapes),
            "files_with_hidden_meta": raw_hidden_meta, "manifests_listing_hidden_arrays": raw_hidden_arrays,
            "npz_with_hidden_arrays": npz_hidden, "hidden_keys_in_public_part": sorted(hidden_words),
            "api_hidden_meta_returned": sum(a["hidden_meta"] for a in api),
            "api_non_bob_entries": sum(bool(a["non_bob_array_entries"]) for a in api)}


def b2(cfg: dict) -> dict:
    d = disclosure(ROOT / cfg["au6_packages"])
    order = []
    for f in sorted((ROOT / cfg["au6_packages"]).glob("*.json")):
        hm = json.loads(f.read_text(encoding="utf-8")).get("hidden_meta", {})
        order.append(s6._cond_name(hm["condition"]) if "condition" in hm else None)
    d["condition_by_package_number"] = order
    return d


# =========================================================================== B3
def b3(cfg: dict) -> dict:
    c3 = cfg["_s3"]
    e6 = c3["e6"]
    g = cfg["generator"]
    seed = cfg["seeds"][0]
    out = {}
    for name, (laws, positive, records) in audit._all_conditions(cfg).items():
        counts = {}
        for arm, sign in (("plus", 1), ("minus", -1)):
            keys = ConstantKeys(e6["key_length"], sign)
            rb, rs = stream(seed, "B3", name, arm, "bob"), stream(seed, "B3", name, arm, "source")
            c = np.zeros((3, 2))
            for _ in range(g["n_series"]):
                v, _ = keyed_series(laws, keys, 0, e6["n_slots"], rb, rs, sampler="bob_first")
                for b in range(3):
                    m = v.basis == b
                    c[b] += [np.sum(v.outcome[m] == 1), np.sum(v.outcome[m] == -1)]
            counts[arm] = c
        homo, zs = [], []
        for b in range(3):
            tab = np.array([counts["plus"][b], counts["minus"][b]])
            homo.append(float(_st.chi2_contingency(tab, correction=False)[1]))
            for arm in ("plus", "minus"):
                n, k = counts[arm][b].sum(), counts[arm][b][0]
                p = laws[arm][b].bob_plus()
                zs.append(float((k - n * p) / np.sqrt(max(n * p * (1 - p), 1e-300))))
        # dependence on the source stream (which carries Alice's record)
        src = {}
        for sampler in ("bob_first", "joint_v1"):
            keys = key_protocol(c3["key_seed"], e6["key_length"], e6["n_slots"]).keys
            same = True
            for y in (0, 1):
                v1, _ = keyed_series(laws, keys, y, e6["n_slots"], stream(seed, "B3s", name), stream(seed, "B3s", name, "src1"),
                                     sampler=sampler)
                v2, _ = keyed_series(laws, keys, y, e6["n_slots"], stream(seed, "B3s", name), stream(seed, "B3s", name, "src2"),
                                     sampler=sampler)
                same &= bool(np.array_equal(v1.outcome, v2.outcome))
            src[sampler] = same
        out[name] = {"positive_control": positive, "alice_records": records,
                     "exact_bob_tv": max(abs(laws["plus"][b].bob_plus() - laws["minus"][b].bob_plus()) for b in range(3)),
                     "homogeneity_p": homo, "z_vs_exact": zs, "counts": {k: v.tolist() for k, v in counts.items()},
                     "bob_independent_of_source_stream": src}
    p_local = [p for r in out.values() if not r["positive_control"] for p in r["homogeneity_p"]]
    return {"conditions": out, "local_min_holm_p": float(np.min(holm(p_local))), "n_local_tests": len(p_local),
            "max_abs_z": max(abs(z) for r in out.values() for z in r["z_vs_exact"])}


# =========================================================================== B4 (S6 rerun, split packages)
def b4(cfg: dict, out_dir: Path) -> dict:
    cfg6 = cfg["_s6"]
    cat = cfg6["_catalog"]
    e6 = cat["e6"]
    protocol = key_protocol(cat["key_seed"], e6["key_length"], e6["n_slots"])
    n = cfg6["n_series_per_symbol"]
    seeds = cfg["seeds_s6_split"]
    pub_dir, hid_dir = out_dir / "s6_split" / "public", out_dir / "s6_split" / "hidden"
    jobs = [(c, s) for c in cfg6["conditions"] for s in seeds]
    order = stream(seeds[0], "B4", "package_order").permutation(len(jobs))
    before = {}
    for pkg_no, j in enumerate(order):
        cond, seed = jobs[j]
        name = s6._cond_name(cond)
        laws, scen = s6.slot_laws(cfg6, cond)
        before[name] = s6.laws_fingerprint(laws)
        symbols = stream(seed, "order", "B4", name).permutation(np.repeat([0, 1], n))
        rb, rs = stream(seed, "bob", "B4", name), stream(seed, "source", "B4", name)
        slot, basis, outcome, action, index = [], [], [], [], []
        for y in symbols:
            v, aud = keyed_series(laws, protocol.keys, int(y), e6["n_slots"], rb, rs, sampler="bob_first")
            slot.append(v.slot)
            basis.append(v.basis)
            outcome.append(v.outcome)
            action.append((aud["action"] == "plus").astype(np.uint8))
            index.append(aud["index"].astype(np.int32))
        pkg = make_package(
            {"bob/slot": np.array(slot, dtype=np.int32), "bob/basis": np.array(basis, dtype=np.uint8),
             "bob/outcome": np.array(outcome, dtype=np.int8), "alice_hidden/action_plus": np.array(action),
             "alice_hidden/joint_index": np.array(index), "truth/symbol": symbols.astype(np.uint8)},
            {"kind": "keyed_pair_stream", "model": StandardQM().describe(), "basis_catalog": list(BASES),
             "keys": protocol.keys.describe(), "t_bob": e6["t_bob"], "n_slots": e6["n_slots"]},
            hidden_meta={"condition": cond, "seed": seed, "scenario": scen.label, "sampler": "bob_first",
                         "nonlocal_elements": scen.nonlocal_elements(), "laws_fingerprint": before[name]})
        write_split_package(pkg, pub_dir / f"pkg_{pkg_no:02d}", hid_dir / f"pkg_{pkg_no:02d}")
    # ---- Bob side: public directory only, all scores first
    disc = disclosure(pub_dir)
    v = cfg6["vectron"]
    dec = s6.VectronKeyDecoder(protocol.keys, len(BASES), v["dimension"], v["codebook_seed"])
    scored = []
    for f in sorted(pub_dir.glob("*.json")):
        a = read_package(f, groups=("bob",))["arrays"]
        scored.append((f.stem, dec.scores(a["bob/basis"], a["bob/slot"], a["bob/outcome"]),
                       s6.matched_filter(protocol.keys, a["bob/slot"], a["bob/outcome"])))
    # ---- evaluation: hidden directory opened only now
    per: dict = {}
    for stem, vs, mf in scored:
        h = read_package(hid_dir / stem, groups=("alice_hidden", "truth"))
        cond = h["manifest"]["hidden_meta"]["condition"]
        if h["manifest"]["public_npz_sha256"] != hashlib.sha256((pub_dir / f"{stem}.npz").read_bytes()).hexdigest():
            raise ValueError(f"{stem}: hidden part does not belong to the public part")
        d = per.setdefault(s6._cond_name(cond), {"condition": cond, "vectron": [], "mf": [], "y": []})
        d["vectron"].extend(vs.tolist())
        d["mf"].extend(mf.tolist())
        d["y"].extend(h["arrays"]["truth/symbol"].astype(int).tolist())
    res = {}
    for name, d in per.items():
        y = np.array(d["y"])
        res[name] = {"condition": d["condition"], "positive_control": bool(d["condition"].get("positive_control")),
                     "vectron": auc_summary(np.array(d["vectron"]), y, cfg["tost_delta"]),
                     "mf": auc_summary(np.array(d["mf"]), y, cfg["tost_delta"])}
    after = {s6._cond_name(c): s6.laws_fingerprint(s6.slot_laws(cfg6, c)[0]) for c in cfg6["conditions"]}
    return {"disclosure_public": disc, "hidden_files": len(list(hid_dir.glob("*.json"))), "conditions": res,
            "fingerprints_identical": before == after}


# =========================================================================== predictions
def evaluate(cfg: dict, R: dict) -> list[dict]:
    out = []

    def add(pid, passed, values):
        spec = next(p for p in cfg["predictions"] if p["id"] == pid)
        out.append({"id": pid, "experiment": spec["experiment"], "statement": spec["statement"], "passed": bool(passed),
                    "values": values})

    if "B2" in R:
        d = R["B2"]
        n = d["packages"]
        add("AB2", d["names_opaque"] and d["distinct_public_meta"] == 1 and d["distinct_bob_structures"] == 1
            and not d["hidden_keys_in_public_part"] and d["files_with_hidden_meta"] == n
            and d["manifests_listing_hidden_arrays"] == n and d["npz_with_hidden_arrays"] == n
            and d["api_hidden_meta_returned"] == 0 and d["api_non_bob_entries"] == 0,
            {k: v for k, v in d.items() if k not in ("directory", "condition_by_package_number")})
    if "B3" in R:
        M = R["B3"]
        C = M["conditions"]
        pos_ok = all(min(r["homogeneity_p"]) < 1e-10 for r in C.values() if r["positive_control"])
        src_bf = all(r["bob_independent_of_source_stream"]["bob_first"] for r in C.values())
        src_jv = all(not r["bob_independent_of_source_stream"]["joint_v1"] for r in C.values())
        add("AB3", M["local_min_holm_p"] > 0.01 and M["max_abs_z"] <= 5 and pos_ok and src_bf and src_jv,
            {"local_min_holm_p": M["local_min_holm_p"], "n_local_tests": M["n_local_tests"], "max_abs_z": M["max_abs_z"],
             "positive_detected": pos_ok, "bob_first_independent_of_source": src_bf, "joint_v1_depends_on_source": src_jv})
    if "B4" in R:
        M = R["B4"]
        d = M["disclosure_public"]
        clean = (d["names_opaque"] and d["distinct_public_meta"] == 1 and d["distinct_bob_structures"] == 1
                 and d["files_with_hidden_meta"] == 0 and d["manifests_listing_hidden_arrays"] == 0
                 and d["npz_with_hidden_arrays"] == 0 and not d["hidden_keys_in_public_part"])
        C = M["conditions"]
        loc = [v for v in C.values() if not v["positive_control"]]
        pos = [v for v in C.values() if v["positive_control"]]
        ph = holm([v[k]["p_two_sided"] for v in loc for k in ("vectron", "mf")])
        diff = max(abs(v["vectron"]["auc"] - v["mf"]["auc"]) for v in C.values())
        add("AB4", clean and M["fingerprints_identical"] and all(v[k]["chance_equivalent"] for v in loc for k in ("vectron", "mf"))
            and float(np.min(ph)) > 0.05 and all(abs(v[k]["auc"] - 0.5) > 0.2 for v in pos for k in ("vectron", "mf"))
            and diff <= 0.03,
            {"public_dir_clean": clean, "local_auc_vectron": [v["vectron"]["auc"] for v in loc],
             "local_auc_mf": [v["mf"]["auc"] for v in loc], "local_min_holm_p": float(np.min(ph)),
             "positive_auc": [v["vectron"]["auc"] for v in pos] + [v["mf"]["auc"] for v in pos], "max_abs_auc_difference": diff})
    return out


# =========================================================================== report and CLI
def report_markdown(cfg: dict, R: dict, preds: list[dict], meta: dict) -> str:
    f = s3._fmt
    L = ["# QHKC-sim — аудит, часть B: проверки перед публикацией (исследовательский прогон)", "",
         f"Конфигурация `{meta['config']}` (sha256 `{meta['config_sha256'][:16]}…`), коммит `{meta['git_commit']}`, "
         f"время {meta['elapsed_s']:.0f} с.", "", "## Предсказания (записаны до прогона)", "",
         "| ID | Что | Итог | Значения |", "|---|---|---|---|"]
    for p in preds:
        vals = "; ".join(f"{k} = {f(v)}" for k, v in p["values"].items() if not isinstance(v, (dict, list)))
        L.append(f"| {p['id']} | {p['experiment']} | {'подтверждено' if p['passed'] else '**не подтверждено**'} | {vals} |")
    if "B1" in R:
        L += ["", "## B1 — POST HOC к AU7 (без предсказания; AU7 остаётся неподтверждённым)", "",
              "| условие E6 | положит. контроль | точный TV Боба | серий Боба, совпавших с прогоном «Алиса всегда одинакова» |",
              "|---|---|---|---|"]
        for k, v in R["B1"]["conditions"].items():
            L.append(f"| {k} | {f(v['positive_control'])} | {v['exact_bob_tv']:.1e} | "
                     f"{v['series_identical_to_constant_alice']} / {v['series']} |")
    if "B2" in R:
        d = R["B2"]
        L += ["", "## B2 — пакеты AU6 на диске", "", "| что видит аналитик с доступом к файлам | значение |", "|---|---|"]
        for k, v in d.items():
            if k not in ("directory", "condition_by_package_number"):
                L.append(f"| {k} | {f(v) if not isinstance(v, list) else (', '.join(v) or '—')} |")
    if "B3" in R:
        L += ["", "## B3 — генератор Боба: распределения при независимой случайности", "",
              "| условие | точный TV | p однородности (X, Y, Z) | max \\|z\\| к точному | не зависит от потока source: bob_first / joint_v1 |",
              "|---|---|---|---|---|"]
        for k, r in R["B3"]["conditions"].items():
            s = r["bob_independent_of_source_stream"]
            L.append(f"| {k} | {r['exact_bob_tv']:.1e} | {', '.join(f'{p:.3g}' for p in r['homogeneity_p'])} | "
                     f"{max(abs(z) for z in r['z_vs_exact']):.2f} | {f(s['bob_first'])} / {f(s['joint_v1'])} |")
    if "B4" in R:
        M = R["B4"]
        L += ["", "## B4 — повтор S6 с раздельными пакетами (формат v3)", "", "| условие | AUC Vectron | AUC MF |", "|---|---|---|"]
        for k, v in M["conditions"].items():
            L.append(f"| {k} | {v['vectron']['auc']:.4f} | {v['mf']['auc']:.4f} |")
        L += ["", "Открытый каталог (что видит Боб): " + "; ".join(
            f"{k} = {f(v) if not isinstance(v, list) else (', '.join(v) or '—')}" for k, v in M["disclosure_public"].items()
            if k != "directory")]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/qhkc_sim_audit_b.json")
    ap.add_argument("--out", default="reports/QHKC_sim_audit/part_b")
    args = ap.parse_args(argv)
    cfg_path = Path(args.config)
    cfg = load_config(cfg_path)
    out = Path(args.out)
    targets = [out / "audit_b_results.json", out / "audit_b_report.md"]
    if any(t.exists() for t in targets) or (out / "s6_split").exists():
        print(f"refusing to overwrite existing results in {out}", file=sys.stderr)
        return 2
    fns = {"B1": b1, "B2": b2, "B3": b3, "B4": lambda c: b4(c, out)}
    t0 = time.time()
    R, timing = {}, {}
    for key, fn in fns.items():
        t = time.time()
        R[key] = fn(cfg)
        timing[key] = time.time() - t
        print(f"{key}: {timing[key]:.1f} s", flush=True)
    R["_timing_s"] = timing
    preds = evaluate(cfg, R)
    meta = {"config": str(cfg_path).replace("\\", "/"), "config_sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
            "git_commit": s3._git_commit(), "elapsed_s": time.time() - t0, "python": sys.version.split()[0],
            "numpy": np.__version__, "platform": platform.platform()}
    out.mkdir(parents=True, exist_ok=True)
    targets[0].write_text(json.dumps(s3._jsonable({"meta": meta, "predictions": preds, "results": R}), ensure_ascii=False,
                                     indent=1), encoding="utf-8", newline="\n")
    targets[1].write_text(report_markdown(cfg, R, preds, meta), encoding="utf-8", newline="\n")
    for p in preds:
        print(f"{p['id']} {p['experiment']}: {'PASS' if p['passed'] else 'FAIL'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
