"""python -m holo_quant.qhkc [--seed 5101] [--out reports] [--quick]: exploratory QHKC run."""
from __future__ import annotations

import argparse
from pathlib import Path

from .experiments import Runner, save

QUICK = {"pair": {"n_slots": 1024, "n_train": 20, "n_test": 30}, "register": {"n_slots": 512, "n_train": 10, "n_test": 15},
         "sequence": {"n_series": 10}, "onset": {"n_slots": 4096, "n_calibration": 40, "n_test": 20, "durations_frames": [4]},
         "extra_source_families": ["projective"], "register_families": ["projective"], "exact_steps": 4,
         "holocube_dimension": 256}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m holo_quant.qhkc", description=__doc__)
    ap.add_argument("--seed", type=int, default=5101, help="exploratory seed (5101-5199)")
    ap.add_argument("--out", default="reports", help="results root")
    ap.add_argument("--quick", action="store_true", help="tiny development run (not a result)")
    args = ap.parse_args(argv)
    cfg = {"seed": args.seed, **(QUICK if args.quick else {})}
    res = Runner(cfg).run()
    name = f"QHKC_{'quick' if args.quick else 'exploratory'}_s{args.seed}"
    for k, p in save(res, Path(args.out) / name).items():
        print(f"{k}: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
