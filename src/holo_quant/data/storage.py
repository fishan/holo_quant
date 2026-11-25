"""Storage: separate files for each data layer + content hashes in a manifest.

Layout of one series directory::

    bob_observations.npz   # BobObservation only (whitelisted keys)
    ground_truth.npz       # hidden labels, Alice's data
    diagnostics.npz        # simulator internals (optional)
    manifest.json          # source, synthetic-leak flag, content sha256 of every file

Hashes are computed over array contents (dtype, shape, bytes), not over the zip container,
whose timestamps change between runs.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ..config import to_jsonable
from .schemas import BobObservation, Diagnostics, GroundTruth, PairBatch

BOB_FILE = "bob_observations.npz"
TRUTH_FILE = "ground_truth.npz"
DIAG_FILE = "diagnostics.npz"
MANIFEST_FILE = "manifest.json"


def array_digest(arrays: Mapping[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for key in sorted(arrays):
        a = np.ascontiguousarray(arrays[key])
        h.update(key.encode("utf-8"))
        h.update(str(a.dtype).encode("utf-8"))
        h.update(str(a.shape).encode("utf-8"))
        h.update(a.tobytes())
    return h.hexdigest()


def batch_digest(batch: PairBatch) -> dict[str, str]:
    return {
        "bob_observations": array_digest(batch.bob.to_arrays()),
        "ground_truth": array_digest(batch.truth.to_arrays()),
        "diagnostics": array_digest(batch.diag.to_arrays()),
    }


def save_arrays(path: Path, arrays: Mapping[str, np.ndarray]) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **dict(arrays))
    return array_digest(arrays)


def load_arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(to_jsonable(obj), indent=2, ensure_ascii=False, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")


def save_batch(
    batch: PairBatch,
    directory: Path,
    *,
    include_diagnostics: bool = True,
    extra: Mapping[str, Any] | None = None,
) -> dict:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    files = {
        "bob_observations": {"file": BOB_FILE, "sha256": save_arrays(directory / BOB_FILE, batch.bob.to_arrays())},
        "ground_truth": {"file": TRUTH_FILE, "sha256": save_arrays(directory / TRUTH_FILE, batch.truth.to_arrays())},
    }
    if include_diagnostics:
        files["diagnostics"] = {"file": DIAG_FILE, "sha256": save_arrays(directory / DIAG_FILE, batch.diag.to_arrays())}
    manifest = {
        "source": batch.source,
        "synthetic_leak": bool(batch.synthetic_leak),
        "n_events": len(batch),
        "series_id": batch.truth.series_id,
        "files": files,
        **dict(extra or {}),
    }
    write_json(directory / MANIFEST_FILE, manifest)
    return manifest


def load_bob_observation(path: Path) -> BobObservation:
    return BobObservation.from_arrays(load_arrays(path))


def load_ground_truth(path: Path) -> GroundTruth:
    return GroundTruth.from_arrays(load_arrays(path))


def load_diagnostics(path: Path) -> Diagnostics:
    return Diagnostics.from_arrays(load_arrays(path))


def load_batch(directory: Path) -> PairBatch:
    directory = Path(directory)
    manifest = json.loads((directory / MANIFEST_FILE).read_text(encoding="utf-8"))
    if not (directory / DIAG_FILE).exists():
        raise FileNotFoundError("diagnostics were not saved for this series; load layers individually")
    return PairBatch(
        bob=load_bob_observation(directory / BOB_FILE),
        truth=load_ground_truth(directory / TRUTH_FILE),
        diag=load_diagnostics(directory / DIAG_FILE),
        source=manifest["source"],
        synthetic_leak=bool(manifest["synthetic_leak"]),
    )
