"""Published experimental records used in stage C (sources, licences and checksums: datasets/external_qhkc/README.md).

Every loader checks the SHA-256 of what it reads; nothing here depends on any model.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

LABELS = ("xp", "xm", "yp", "ym", "zp", "zm")                # prepared states; index ^ 1 is the orthogonal one
BASES = ("x", "y", "z")


def checked(root, name: str, sha: dict) -> Path:
    path = Path(root) / name
    if not path.exists():
        raise SystemExit(f"{path} is missing; see datasets/external_qhkc/README.md")
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    if got != sha[name]:
        raise SystemExit(f"{path}: SHA-256 {got} differs from the registered {sha[name]}")
    return path


# ---------------------------------------------------------------------- Delft Bell tests
# heralding windows (ps) and filters of the authors' analysis scripts (Supplementary Information E, K; arXiv:1603.05705)
DELFT = {"bell_open_data.txt": dict(start=(5426350, 5425700), length=52450, plus=None),
         "bell_open_data_2_old_detector.txt": dict(start=(5426000, 5425100), length=50000, plus=(4000, 2500)),
         "bell_open_data_2_new_detector.txt": dict(start=(5425300, 5425100), length=50000, plus=(4000, 2500))}


def delft(root, names, sha) -> dict[str, np.ndarray]:
    """Records (a, b, x, y in {0,1}; x = 1: photon detected, outcome +1), psi = -1/+1, valid = Bell trial."""
    out = {k: [] for k in ("a", "b", "x", "y", "psi", "valid")}
    for name in names:
        d = np.loadtxt(checked(root, name, sha), delimiter=",", usecols=range(1, 17), dtype=np.int64, ndmin=2)
        w = DELFT[name]
        t1, c1, t2, c2 = d[:, 2], d[:, 3], d[:, 4], d[:, 5]
        start = np.asarray(w["start"])
        same = c1 == c2
        len2 = np.where(same, np.asarray(w["plus"] or (0, 0))[c2], w["length"])
        in1 = (t1 >= start[c1]) & (t1 < start[c1] + w["length"])
        in2 = (t2 >= start[c2] + 250000) & (t2 < start[c2] + 250000 + len2)
        fresh = ((d[:, 14:16] == 0) | (d[:, 14:16] > 250)).all(1)
        quiet = (d[:, 12:14] == 0).all(1)
        click = (d[:, 10:12] > 10620) & (d[:, 10:12] <= 10620 + 3700)
        for k, v in (("a", d[:, 6]), ("b", d[:, 7]), ("x", click[:, 0]), ("y", click[:, 1]),
                     ("psi", np.where(same, 1, -1)), ("valid", in1 & in2 & fresh & quiet)):
            out[k].append(v.astype(np.int64))
    return {k: np.concatenate(v) for k, v in out.items()}


def bell_table(r: dict, mask) -> np.ndarray:
    """Counts [a, b, x, y] with outcome order (+1, -1)."""
    t = np.zeros((2, 2, 2, 2), dtype=np.int64)
    np.add.at(t, (r["a"][mask], r["b"][mask], 1 - r["x"][mask], 1 - r["y"][mask]), 1)
    return t


# ---------------------------------------------------------------------- multi-time process tomography
def tomography_counts(root, name: str, sha) -> dict[str, np.ndarray]:
    """Counts per LABEL: [prep A, basis B, prep label after B, basis C, outcome B, outcome C]."""
    raw = json.loads(checked(root, name, sha).read_text(encoding="utf-8"))
    out = {}
    for run, d in raw.items():
        n = np.zeros((6, 3, 6, 3, 2, 2), dtype=np.int64)
        for key, c in d.items():
            i, j, k, l = key.split(",")
            for o, v in c.items():
                n[LABELS.index(i), BASES.index(j), LABELS.index(k), BASES.index(l), int(o[0]), int(o[1])] = v
        out[run] = n
    return out


def relabel(n: np.ndarray) -> np.ndarray:
    """Labels <-> physical circuits (an involution). The state after B is prepared by a rotation without
    feed-forward, so one circuit yields the label k with outcome 0 and the orthogonal label with outcome 1."""
    m = n.copy()
    m[..., 1, :] = n[:, :, [1, 0, 3, 2, 5, 4]][..., 1, :]
    return m


# ---------------------------------------------------------------------- two coupled phase qubits
def ucsb(root, sha) -> dict:
    d = json.loads(checked(root, "tomography.json", sha).read_text(encoding="utf-8"))
    p = np.asarray(d["p01_p10_p11"])
    return {"settings": d["settings"], "p": np.column_stack([1 - p.sum(1), p]),
            **{k: np.asarray(d[k + "_real"]) + 1j * np.asarray(d[k + "_imag"]) for k in ("R1", "R2")}}
