"""Encoding on disk: only Bob's file is read; vectors and manifests are stored reproducibly."""
from pathlib import Path

import numpy as np
import pytest

from _helpers import pauli_measurements
from holo_quant.cli import main
from holo_quant.config import EncoderConfig
from holo_quant.data.schemas import LeakageError
from holo_quant.data.storage import BOB_FILE, DIAG_FILE, TRUTH_FILE, array_digest, save_batch
from holo_quant.encoding import QuantumVectorEncoder, encode_run, load_encoded, save_encoded
from holo_quant.encoding.pipeline import ENCODING_MANIFEST, VECTORS_FILE, read_manifest
from holo_quant.quantum import LocalEngine, MeasurementBasis, build_schedule
from holo_quant.rng import RngStreams

BASES = [MeasurementBasis.preset(b) for b in "XYZ"]
SMALL = EncoderConfig(dimension=4096, window_size=50, hrr_seq_dim=1024)


def _raw_run(root: Path, series=("main",), n=1_000) -> Path:
    run = root / "raw" / "TEST_RUN"
    for i, name in enumerate(series):
        st = RngStreams(i)
        batch = LocalEngine().generate(build_schedule(n, pauli_measurements(), BASES, st), st)
        save_batch(batch, run / name)
    return run


def test_save_load_roundtrip(tmp_path):
    enc = QuantumVectorEncoder(SMALL)
    run = _raw_run(tmp_path)
    from holo_quant.data.storage import load_bob_observation

    batch = enc.encode_observation(load_bob_observation(run / "main" / BOB_FILE))
    manifest = save_encoded(batch, tmp_path / "enc", encoder=enc)
    loaded = load_encoded(tmp_path / "enc")
    assert np.array_equal(loaded.vectors, batch.vectors) and loaded.vectors.dtype == np.complex64
    assert loaded.blocks == batch.blocks and loaded.encoder_hash == enc.encoder_hash
    assert manifest["n_windows"] == 20 and manifest["dimension"] == 4096
    assert set(manifest["blocks"]) == set(enc.layout.names)


def test_encode_run_needs_only_bobs_file(tmp_path):
    run = _raw_run(tmp_path)
    (run / "main" / TRUTH_FILE).unlink()
    (run / "main" / DIAG_FILE).unlink()
    out = encode_run(run, encoder=QuantumVectorEncoder(SMALL), output_root=tmp_path / "encoded")
    target = Path(out["main"])
    assert (target / VECTORS_FILE).exists() and (target / ENCODING_MANIFEST).exists()
    manifest = read_manifest(target)
    with np.load(run / "main" / BOB_FILE) as z:
        assert manifest["source_bob_sha256"] == array_digest({k: z[k] for k in z.files})


def test_encode_run_rejects_a_bob_file_with_extra_keys(tmp_path):
    run = _raw_run(tmp_path)
    with np.load(run / "main" / BOB_FILE) as z:
        arrays = {k: z[k] for k in z.files}
    arrays["alice_outcome"] = np.zeros(len(arrays["outcome"]), dtype=np.int8)
    np.savez(run / "main" / BOB_FILE, **arrays)
    with pytest.raises(LeakageError):
        encode_run(run, encoder=QuantumVectorEncoder(SMALL), output_root=tmp_path / "encoded")


def test_series_selection(tmp_path):
    run = _raw_run(tmp_path, series=("main", "noise_p0.1/pauli"))
    out = encode_run(run, series=["all"], encoder=QuantumVectorEncoder(SMALL), output_root=tmp_path / "encoded")
    assert set(out) == {"main", "noise_p0.1/pauli"}
    with pytest.raises(FileNotFoundError):
        encode_run(run, series=["missing"], encoder=QuantumVectorEncoder(SMALL), output_root=tmp_path / "encoded")


def test_encoding_is_reproducible_on_disk(tmp_path):
    run = _raw_run(tmp_path)
    a = encode_run(run, encoder=QuantumVectorEncoder(SMALL), output_root=tmp_path / "e1")
    b = encode_run(run, encoder=QuantumVectorEncoder(SMALL), output_root=tmp_path / "e2")
    assert read_manifest(a["main"])["sha256"] == read_manifest(b["main"])["sha256"]


def test_cli_run_with_encode_and_encode_command(tmp_path, capsys):
    code = main(["run", "A", "--pairs", "5000", "--alpha", "0.001", "--out", str(tmp_path), "--encode"])
    out = capsys.readouterr().out
    assert code == 0 and "encoded main: 20 windows x 16384" in out
    run_dir = next((tmp_path / "raw").iterdir())
    code = main(["encode", str(run_dir), "--series", "all", "--preset", "statistics", "--window", "100",
                 "--encoded-out", str(tmp_path / "enc2")])
    assert code == 0
    assert len(list((tmp_path / "enc2").rglob(VECTORS_FILE))) == 3  # main, invariance, readout
