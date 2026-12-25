"""Reader of the published counts. Nothing downloaded is executed; only CSV files inside the archives and the authors' text summaries are read.

A job holds 100 circuits in random order. In every circuit each pair g has its own randomly shuffled setting i = a + 2 b: a turns the phase of the
last pulse of Alice's qubit, b that of Bob's. The rightmost bit of a key is the first classical bit (Alice).
"""
from __future__ import annotations

import csv
import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PM = lambda *c: tuple((k - 1, k + 1) for k in c)                                       # noqa: E731   source qubit k, A = k - 1, B = k + 1
BR, SH = PM(2, 8, 12, 40, 45, 68, 80, 84, 96, 107, 114, 123), PM(5, 12, 22, 29, 38, 44, 48, 61, 81, 95, 103, 118, 124)
KI = ((11, 13), (80, 82), (24, 26), (31, 36), (92, 101), (9, 16), (38, 40), (77, 79), (54, 63), (123, 125), (84, 86), (119, 121), (15, 21))
KY = ((55, 67), (34, 44), (29, 31), (101, 103), (7, 9), (74, 88), (94, 96), (25, 27), (63, 72), (38, 40), (58, 60), (21, 23))
OLD, NEW = "13771265", "15633320"
# device, test -> record, archive, the authors' summary, pairs (Alice's qubit, Bob's qubit)
SETS = {
    ("kyoto", "a"): (OLD, "results-ky1-aug24", "kyoto1-big", (*KY, (80, 91))), ("kyoto", "b"): (OLD, "results-ky1xx-aug24", "kyoto1-big00", (*KY, (80, 90))),
    ("kyoto", "c"): (OLD, "results-ky3xx-aug24", "kyoto3-big00", ((11, 31), (77, 81), (60, 64), (42, 59), (116, 120), (68, 85), (15, 33), (84, 103), (97, 113))),
    ("brisbane", "a"): (OLD, "results-br1-aug24", "brisbane1-big", BR), ("brisbane", "b"): (OLD, "results-br1xx-aug24", "brisbane1-big00", BR),
    ("brisbane", "c"): (OLD, "results-br3xx-aug24", "brisbane3-big00", ((41, 62), (76, 95), (15, 25), (7, 11), (28, 45), (82, 86), (111, 125), (100, 116), (44, 65))),
    ("sherbrooke", "a"): (OLD, "results-sh1-aug24", "sherbrooke1-big", SH), ("sherbrooke", "b"): (OLD, "results-sh1xx-aug24", "sherbrooke1-big00", SH),
    ("sherbrooke", "c"): (OLD, "results-sh3xx-aug24", "sherbrooke3-big00", ((109, 117), (49, 66), (68, 85), (92, 99), (34, 40), (27, 46), (120, 124), (52, 71))),
    ("kyiv", "a"): (OLD, "results-ki1-aug24", "kyiv1-big", KI), ("kyiv", "b"): (OLD, "results-ki1xx", "kyiv1-big00", KI),
    ("kyiv", "c"): (OLD, "results-ki3", "kyiv3-big00", ((97, 110), (26, 30), (3, 14), (62, 66), (43, 60), (105, 123), (18, 39), (6, 10))),
}
NEWER = {"brisbane25": ("results-br-objn", "brisbane-obj-apr25"), "sherbrooke25": ("results-sh-objn", "sherbrooke-obj-apr25"),
         "torino25": ("results-torino", "torino-obj-May25"), "kingston25": ("results-kingston", "kingston-obj-May25")}


@dataclass
class Records:
    """zeros[job, circuit, pair, side]: fraction of outcome 0; corr: E(AB); setting[job, circuit, pair, side]; shots per circuit; total counts."""
    zeros: np.ndarray
    corr: np.ndarray
    setting: np.ndarray
    shots: int
    counts: np.ndarray                                                                 # [setting i, pair, A, B] summed over everything


def read(root: Path, record: str, archive: str, bits: tuple[int, int] = (0, 1)) -> Records:
    """``bits``: positions (from the right) of Alice's and Bob's bit in the keys."""
    z = zipfile.ZipFile(Path(root) / record / f"{archive}.zip")
    names = sorted((n for n in z.namelist() if re.search(r"results_tests_\d+\.csv$", n)), key=lambda n: int(re.search(r"(\d+)\.csv$", n)[1]))
    jobs, settings = [], []
    for n in names:
        rows = list(csv.reader(io.StringIO(z.read(n).decode())))
        head, body = rows[0], np.array(rows[1:], dtype=float)
        pairs = int(body[:, head.index("q")].max()) + 1
        joint = np.zeros((len(body), 2, 2))
        for k, h in enumerate(head):
            if re.fullmatch(r"[01]{2,}", h):
                joint[:, int(h[-1 - bits[0]]), int(h[-1 - bits[1]])] += body[:, k]
        order = np.lexsort((body[:, head.index("q")], np.arange(len(body)) // pairs))
        jobs.append(joint[order].reshape(-1, pairs, 2, 2))
        settings.append(body[order, head.index("i")].astype(int).reshape(-1, pairs))
    joint, i = np.array(jobs), np.array(settings)
    shots = joint.sum((-1, -2))
    if np.ptp(shots) != 0:
        raise ValueError(f"{archive}: unequal numbers of shots")
    p = joint / shots[..., None, None]
    total = np.array([[joint[..., g, :, :][i[..., g] == s].sum(0) for g in range(i.shape[2])] for s in range(4)])
    return Records(np.stack([p[..., 0, :].sum(-1), p[..., :, 0].sum(-1)], -1), p[..., 0, 0] + p[..., 1, 1] - p[..., 0, 1] - p[..., 1, 0],
                   np.stack([i % 2, i // 2], -1), int(shots.flat[0]), total)


def published(root: Path, record: str, summary: str) -> list[list[int]]:
    """The authors' four count differences per pair: Alice's zeros for a = 0, 1 (b = 0 minus 1), Bob's zeros for b = 0, 1 (a = 0 minus 1)."""
    text = (Path(root) / record / f"{summary}.txt").read_text(encoding="utf-8", errors="replace")
    blocks = re.split(r"qubit:\s*\d+", text)[1:]
    return [[int(float(re.search(rf"^{k}\s+(-?[\d.]+)", b.split("Signaling AB")[1], re.M)[1])) for k in ("00-01", "10-11", "00-10", "01-11")] for b in blocks]


def differences(counts: np.ndarray) -> np.ndarray:
    a, b = counts[..., 0, :].sum(-1), counts[..., :, 0].sum(-1)                         # [setting, pair]
    return np.array([a[0] - a[2], a[1] - a[3], b[0] - b[1], b[2] - b[3]]).T.astype(int)


def chip(root: Path, record: str, device: str) -> tuple[dict, dict]:
    """Drive frequency (MHz) of every qubit (not published for the 2025 Heron processors) and the coupling graph, from the calibration file."""
    path = next((Path(root) / record).glob(f"ibm_{device}_calibrations_*.csv"))
    rows = list(csv.reader(io.StringIO(path.read_text(encoding="utf-8"))))
    k = rows[0].index("Frequency (GHz)") if "Frequency (GHz)" in rows[0] else None
    f = {int(r[0]): 1000 * float(r[k]) for r in rows[1:] if k is not None and r[k]}
    near: dict = {int(r[0]): set() for r in rows[1:]}
    for r in rows[1:]:
        for x, y in re.findall(r"(?<![\d_.])(\d+)_(\d+):", ";".join(r)):
            near[int(x)].add(int(y))
            near[int(y)].add(int(x))
    return f, near


def distance(near: dict, a: int, b: int) -> int:
    seen, front, d = {a}, {a}, 0
    while b not in seen:
        front = {y for x in front for y in near[x]} - seen
        if not front:
            return 99
        seen |= front
        d += 1
    return d
