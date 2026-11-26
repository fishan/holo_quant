"""QHKC exploratory diagnostic: replicate the controls of block P / N and the transition F1 of E3 on
fresh exploratory seeds (same code as the main run, E1 restricted to pair_stream/phi_plus/projective).

    PYTHONPATH=src python scripts/qhkc_replicate_controls.py 5102 5103 5104 5105 5106 --out <json>

Not confirmatory. Purpose: decide whether single borderline control values of one run (e.g. the
within-frame shuffle AUC) are chance fluctuations or systematic.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from holo_quant.config import to_jsonable
from holo_quant.qhkc.experiments import Runner

RESTRICT = {"families": ["projective"], "extra_sources": [], "register_families": []}


def one(seed: int) -> dict:
    run = Runner({"seed": seed, **RESTRICT}, log=lambda *a: None)
    e1 = run.e1()["pair_stream/phi_plus/projective"]
    pn = run.positive_and_negative()
    seq = run.sequences()
    neg = pn["negative"]
    return {
        "seed": seed,
        "physics_C1_vs_C2_mf_delta": e1["C1_vs_C2"]["mf_delta"]["auc"],
        "positive_mf_delta": {e: v["mf_delta"]["auc"] for e, v in pn["positive"].items()},
        "decoy_keys_orthogonal": neg["decoy_keys"]["auc"],
        "decoy_keys_random": neg["random_decoy_cross_talk"]["auc"],
        "random_decoy_predicted_shift": neg["random_decoy_cross_talk"]["predicted_mean_shift"],
        "within_frame_shuffle": neg["within_frame_shuffle"]["auc"],
        "label_permutation": neg["label_permutation"]["auc"],
        "f1_minus_null": {k: v["transition_f1"] - v["transition_f1_permutation_null"] for k, v in seq.items()},
        "bit_error": {k: v["bit_error"]["rate"] for k, v in seq.items()},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("seeds", type=int, nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    rows = []
    for s in args.seeds:
        rows.append(one(s))
        r = rows[-1]
        print(f"seed {s}: shuffle {r['within_frame_shuffle']:.3f}  decoy(orth) {r['decoy_keys_orthogonal']:.3f}  "
              f"decoy(random) {r['decoy_keys_random']:.3f}  label perm {r['label_permutation']:.3f}  "
              f"F1-null C3/C5 pair {r['f1_minus_null']['C3/pair_stream/projective']:+.3f} "
              f"{r['f1_minus_null']['C5/pair_stream/projective']:+.3f}", flush=True)
    summary = {}
    for key in ("within_frame_shuffle", "decoy_keys_orthogonal", "decoy_keys_random", "label_permutation",
                "physics_C1_vs_C2_mf_delta"):
        v = np.array([r[key] for r in rows])
        summary[key] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else None,
                        "values": v.tolist()}
    for k in rows[0]["f1_minus_null"]:
        v = np.array([r["f1_minus_null"][k] for r in rows])
        summary[f"f1_minus_null/{k}"] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else None,
                                         "values": v.tolist()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(to_jsonable({"status": "exploratory diagnostic", "restrict": RESTRICT,
                                                "rows": rows, "summary": summary}), indent=1), encoding="utf-8")
    print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
