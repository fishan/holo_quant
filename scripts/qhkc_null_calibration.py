"""QHKC exploratory diagnostic: large-sample calibration of the E1 null (pair stream, alice_first order).

    PYTHONPATH=src python scripts/qhkc_null_calibration.py --seed 5107 --series 4000 --out <json>

For one configuration (default pair_stream / phi_plus / projective, 4096 slots, the run's keys) it
simulates `series` series under C1 (K0) and C2 (K1) and checks, with Bob's matched filter Delta S:
* global AUC (SE ~ 0.0065 at 4000 + 4000) and two-sample KS test of the Delta S distributions;
* var(Delta S) against the theoretical value (1 - m^2) * 2 (1 - rho) / N for this source (m = 0);
* the spread of block AUCs (blocks of 200 + 200, as in E1) against the null SE sqrt((n0+n1+1)/(12 n0 n1)).
Not confirmatory.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

from holo_quant.config import to_jsonable
from holo_quant.qhkc import decoders
from holo_quant.qhkc.experiments import EXPLORATORY_SEEDS, RESERVED_SEEDS
from holo_quant.qhkc.keys import make_keys
from holo_quant.qhkc.model import PhysicsConfig, program_constant, simulate
from holo_quant.qhkc.stats import auc_summary
from holo_quant.qhkc.view import Protocol
from holo_quant.rng import RngStreams


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=5107)
    ap.add_argument("--series", type=int, default=4000)
    ap.add_argument("--family", default="projective")
    ap.add_argument("--block", type=int, default=200)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.seed in RESERVED_SEEDS or args.seed not in EXPLORATORY_SEEDS:
        raise SystemExit("exploratory seeds 5101-5199 only")
    keys = make_keys(1, 256)
    protocol = Protocol(keys, 4096)
    cfg = PhysicsConfig(family=args.family)
    root = RngStreams(args.seed).child("QHKC-null-calibration")
    ds = {}
    for c in (0, 1):
        prog = program_constant(protocol, c)
        ds[c] = np.array([decoders.series_features(simulate(protocol, prog, cfg, root.child(f"class{c}").child(str(i))).bob,
                                                   protocol)["mf_delta"] for i in range(args.series)])
    y = np.r_[np.zeros(args.series), np.ones(args.series)].astype(int)
    glob = auc_summary(np.r_[ds[0], ds[1]], y)
    ks = stats.ks_2samp(ds[0], ds[1])
    rho = keys.cross_correlation()
    var_theory = 2 * (1 - rho) / protocol.n_slots
    var_obs = [float(np.var(ds[c], ddof=1)) for c in (0, 1)]
    nb = args.series // args.block
    block_auc = []
    for b in range(nb):
        sl = slice(b * args.block, (b + 1) * args.block)
        block_auc.append(auc_summary(np.r_[ds[0][sl], ds[1][sl]], np.r_[np.zeros(args.block), np.ones(args.block)].astype(int))["auc"])
    block_auc = np.array(block_auc)
    se0 = float(np.sqrt((2 * args.block + 1) / (12 * args.block ** 2)))
    s2 = float(np.var(block_auc, ddof=1))
    out = {"status": "exploratory diagnostic", "seed": args.seed, "config": cfg.describe(), "series_per_class": args.series,
           "global_auc": glob, "ks_2samp": {"statistic": float(ks.statistic), "p": float(ks.pvalue)},
           "mean_delta_s": [float(ds[0].mean()), float(ds[1].mean())],
           "var_delta_s": {"observed": var_obs, "theory": var_theory, "ratio": [v / var_theory for v in var_obs]},
           "block_auc": {"block": args.block, "n_blocks": nb, "mean": float(block_auc.mean()), "sd": float(np.sqrt(s2)),
                         "null_se": se0, "chi2_p_two_sided": float(2 * min(stats.chi2.sf((nb - 1) * s2 / se0 ** 2, nb - 1),
                                                                              stats.chi2.cdf((nb - 1) * s2 / se0 ** 2, nb - 1))),
                         "max_abs_z": float(np.max(np.abs(block_auc - 0.5)) / se0), "values": block_auc.tolist()}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(to_jsonable(out), indent=1), encoding="utf-8")
    print(f"global AUC {glob['auc']:.4f} CI [{glob['ci95'][0]:.4f}, {glob['ci95'][1]:.4f}] p {glob['p_two_sided']:.3f}; "
          f"KS p {ks.pvalue:.3f}; var ratio {var_obs[0] / var_theory:.3f} {var_obs[1] / var_theory:.3f}; "
          f"block AUC sd {np.sqrt(s2):.4f} vs null {se0:.4f} (chi2 p {out['block_auc']['chi2_p_two_sided']:.3f}, "
          f"{nb} blocks, max |z| {out['block_auc']['max_abs_z']:.2f})")
    print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
