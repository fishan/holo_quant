"""Encoding pipeline on disk.

``encode_run`` reads ONLY ``bob_observations.npz`` of each series: ground truth and diagnostics
are never opened, so the encoded vectors physically cannot depend on hidden data.

Output: ``datasets/encoded/<run_id>/<series>/quantum_vectors.npz`` + ``encoding_manifest.json``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

from ..data.schemas import BobObservation
from ..data.storage import BOB_FILE, array_digest, load_arrays, write_json
from .base import EncodedBatch
from .vector_encoder import QuantumVectorEncoder

VECTORS_FILE = "quantum_vectors.npz"
ENCODING_MANIFEST = "encoding_manifest.json"


def block_norm_summary(batch: EncodedBatch) -> dict[str, dict[str, float]]:
    out = {}
    for name in batch.blocks:
        norms = np.linalg.norm(batch.block(name), axis=1) if len(batch) else np.zeros(0)
        out[name] = {"mean": float(norms.mean()) if norms.size else 0.0, "std": float(norms.std()) if norms.size else 0.0}
    return out


def save_encoded(batch: EncodedBatch, directory: Path, *, encoder: QuantumVectorEncoder | None = None, extra: dict | None = None) -> dict:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    names = list(batch.blocks)
    arrays = {
        "vectors": batch.vectors,
        "window_ids": batch.window_ids,
        "block_names": np.array(names, dtype=np.str_),
        "block_starts": np.array([batch.blocks[n].start for n in names], dtype=np.int64),
        "block_stops": np.array([batch.blocks[n].stop for n in names], dtype=np.int64),
        "encoder_hash": np.array(batch.encoder_hash, dtype=np.str_),
    }
    np.savez(directory / VECTORS_FILE, **arrays)  # random-looking complex data does not compress
    manifest = {
        "file": VECTORS_FILE,
        "sha256": array_digest(arrays),
        "n_windows": len(batch),
        "dimension": batch.dimension,
        "dtype": str(batch.vectors.dtype),
        "encoder_hash": batch.encoder_hash,
        "blocks": {n: [batch.blocks[n].start, batch.blocks[n].stop] for n in names},
        "block_norms": block_norm_summary(batch),
        **({"encoder": encoder.describe()} if encoder is not None else {}),
        **(extra or {}),
    }
    write_json(directory / ENCODING_MANIFEST, manifest)
    return manifest


def load_encoded(path: Path) -> EncodedBatch:
    path = Path(path)
    if path.is_dir():
        path = path / VECTORS_FILE
    z = load_arrays(path)
    blocks = {str(n): slice(int(a), int(b)) for n, a, b in zip(z["block_names"].tolist(), z["block_starts"], z["block_stops"])}
    return EncodedBatch(z["vectors"], z["window_ids"], str(z["encoder_hash"].item()), blocks)


def encode_bob_file(bob_path: Path, encoder: QuantumVectorEncoder) -> tuple[EncodedBatch, str]:
    """Encode one series from its Bob file alone. Returns the batch and the Bob data digest."""
    arrays = load_arrays(bob_path)
    bob = BobObservation.from_arrays(arrays)  # rejects any file with keys beyond Bob's whitelist
    return encoder.encode_observation(bob), array_digest(arrays)


def find_series(raw_run_dir: Path) -> list[str]:
    raw_run_dir = Path(raw_run_dir)
    return sorted(str(p.parent.relative_to(raw_run_dir).as_posix()) for p in raw_run_dir.rglob(BOB_FILE))


def encode_run(
    raw_run_dir: Path,
    *,
    series: Sequence[str] = ("main",),
    encoder: QuantumVectorEncoder | None = None,
    output_root: Path | str = "datasets/encoded",
) -> dict[str, str]:
    raw_run_dir = Path(raw_run_dir)
    encoder = encoder or QuantumVectorEncoder()
    available = find_series(raw_run_dir)
    selected = available if list(series) == ["all"] else list(series)
    missing = [s for s in selected if s not in available]
    if missing:
        raise FileNotFoundError(f"series {missing} not found in {raw_run_dir}; available: {available}")
    out = {}
    for name in selected:
        bob_path = raw_run_dir / name / BOB_FILE
        batch, bob_digest = encode_bob_file(bob_path, encoder)
        target = Path(output_root) / raw_run_dir.name / name
        save_encoded(batch, target, encoder=encoder,
                     extra={"source_bob_file": str(bob_path), "source_bob_sha256": bob_digest, "run_id": raw_run_dir.name, "series": name})
        out[name] = str(target)
    return out


def read_manifest(directory: Path) -> dict:
    return json.loads((Path(directory) / ENCODING_MANIFEST).read_text(encoding="utf-8"))
