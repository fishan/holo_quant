"""Classical detector imperfections: symmetric readout flips and losses (no click)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import SideNoise
from ..data.schemas import NO_CLICK


@dataclass(frozen=True)
class DetectorModel:
    flip_prob: float = 0.0
    loss_prob: float = 0.0

    def __post_init__(self) -> None:
        for name in ("flip_prob", "loss_prob"):
            v = float(getattr(self, name))
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1]")
            object.__setattr__(self, name, v)

    @classmethod
    def from_side_noise(cls, noise: SideNoise) -> "DetectorModel":
        return cls(flip_prob=noise.detector_flip, loss_prob=noise.loss)

    def apply(self, true_outcomes: np.ndarray, u_flip: np.ndarray, u_loss: np.ndarray) -> np.ndarray:
        """Observed outcomes. Entries that are already -1 (nothing to detect) stay -1.

        Uniforms are drawn by the caller for EVERY event so that stream consumption never
        depends on the outcomes or on anybody's choices.
        """
        out = np.array(true_outcomes, dtype=np.int8, copy=True)
        valid = out >= 0
        flip = valid & (np.asarray(u_flip) < self.flip_prob)
        out[flip] = 1 - out[flip]
        lost = valid & (np.asarray(u_loss) < self.loss_prob)
        out[lost] = NO_CLICK
        return out
