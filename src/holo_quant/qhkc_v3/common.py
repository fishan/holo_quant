"""Shared plumbing of the v3 studies: configuration, provenance, output directories, plot style."""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#56B4E9", "#E69F00")      # Okabe & Ito (CVD-safe)
MARKERS = ("o", "s", "^", "D", "v", "P")


def commit() -> str:
    try:
        run = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout.strip()   # noqa: E731
        return run("rev-parse", "HEAD") + ("-dirty" if run("status", "--porcelain") else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def verdict_table(predictions: dict, verdict: dict) -> list[str]:
    return ["| | Предсказание | Итог |", "|---|---|---|"] + [
        f"| {k} | {predictions[k]} | {'выполнено' if verdict[k] else '**НЕ выполнено**'} |" for k in predictions]


def axes(n: int = 1, width: float = 5.2, height: float = 3.8):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, n, figsize=(width * n, height), squeeze=False, layout="constrained")
    for a in ax[0]:
        a.grid(True, color="#dddddd", linewidth=0.6)
        a.set_axisbelow(True)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    return fig, list(ax[0])


def study_main(doc: str, run, report, figures=None, argv=None) -> None:
    """CLI of a study: run(cfg) -> (results, arrays); never overwrites an output directory."""
    import numpy as np

    ap = argparse.ArgumentParser(description=doc)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists; results are never overwritten")
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    head, t0 = commit(), time.perf_counter()
    res, arrays = run(cfg)
    res = {"study": cfg["study"], "commit": head, "python": platform.python_version(), "config": cfg,
           "seconds": time.perf_counter() - t0, **res}
    out.mkdir(parents=True)
    (out / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    if arrays:
        np.savez_compressed(out / "records.npz", **arrays)
    if figures:
        figures(res, arrays, out)
    (out / "report.md").write_text(report(res), encoding="utf-8")
    print(json.dumps(res["verdict"]), f"{res['seconds']:.0f} s")
