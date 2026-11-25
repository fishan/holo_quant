"""Development check of the CubePair on DEDICATED development series (seeds 9001-9004).

The main datasets in datasets/ are deliberately not used: their first analysis against Alice's
labels belongs to the preregistered stage-4 decoding experiments.

    PYTHONPATH=src python scripts/dev_cube_check.py      (~1.5 min)
"""
from __future__ import annotations

import time

import numpy as np

from holo_quant.analysis.metrics import auc_standard_error, roc_auc
from holo_quant.analysis.windows import conditional_observation, window_labels
from holo_quant.config import HolographicConfig
from holo_quant.encoding import QuantumVectorEncoder
from holo_quant.experiments.controls import SyntheticLeakSource
from holo_quant.holographic import CubePair
from holo_quant.quantum import AliceCondition, CausalEngine, LocalEngine, MeasurementBasis, UnitarySpec, build_schedule
from holo_quant.rng import RngStreams

W = 250
BASES = [MeasurementBasis.preset(b) for b in "XYZ"]
ENC = QuantumVectorEncoder()
I_X = (AliceCondition("I"), AliceCondition("X", UnitarySpec("X")))
M_Z_X = (AliceCondition("M_Z", basis=MeasurementBasis.preset("Z")), AliceCondition("M_X", basis=MeasurementBasis.preset("X")))


def block_series(source, conds, seed, n_windows=320):
    st = RngStreams(seed)
    batch = source.generate(build_schedule(W * n_windows, conds, BASES, st, design="blocks", block_size=W), st)
    enc = ENC.encode_observation(batch.bob)
    return enc.vectors, window_labels(batch.truth, enc.window_ids, W)


def conditional_series(seed):
    """Windows of Bob's events where Alice measured Z: class = Alice's outcome (needs her data)."""
    st = RngStreams(seed)
    batch = CausalEngine().generate(build_schedule(W * 960, M_Z_X, BASES, st), st)
    parts, labels = [], []
    for a in (0, 1):
        enc = ENC.encode_observation(conditional_observation(batch, labels=0, alice_outcome=a))
        parts.append(enc.vectors)
        labels.append(np.full(len(enc), a))
    return np.vstack(parts), np.concatenate(labels)


def evaluate(train, test, config):
    (xt, yt), (xq, yq) = train, test
    pair = CubePair(config).fit(xt[yt == 0], xt[yt == 1])
    auc = roc_auc(-pair.delta(xq), yq)
    return auc, auc_standard_error(auc, int(yq.sum()), int((1 - yq).sum()))


def main() -> None:
    t0 = time.time()
    cases = {
        "quantum null A (I vs X)": [block_series(CausalEngine(), I_X, s) for s in (9001, 9002)],
        "unconditional steering (Z vs X)": [block_series(CausalEngine(), M_Z_X, s) for s in (9001, 9002)],
        "synthetic leak eps=0.01": [block_series(SyntheticLeakSource.alternating(LocalEngine(), 0.01, 2), I_X, s) for s in (9001, 9002)],
        "synthetic leak eps=0.02": [block_series(SyntheticLeakSource.alternating(LocalEngine(), 0.02, 2), I_X, s) for s in (9001, 9002)],
        "conditional steering (a=0 vs a=1)": [conditional_series(s) for s in (9003, 9004)],
    }
    print(f"data + encoding: {time.time() - t0:.1f} s")
    print(f"{'backend':8} {'response':12} " + " | ".join(cases))
    for backend in ("fhrr", "hrr", "vectron"):
        for response in ("correlation", "energy", "distance"):
            config = HolographicConfig(backend=backend, response=response)
            cells = [f"{a:.3f}+-{s:.3f}" for a, s in (evaluate(tr, te, config) for tr, te in cases.values())]
            print(f"{backend:8} {response:12} " + " | ".join(cells))
    print(f"total: {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
