"""Source of entangled pairs: the four Bell states, optionally with Werner (white) noise."""
from __future__ import annotations

import numpy as np

from .linalg import CDTYPE
from .state import QuantumState

_S = 1.0 / np.sqrt(2.0)
BELL_STATE_VECTORS: dict[str, np.ndarray] = {
    "PHI_PLUS": np.array([_S, 0, 0, _S], dtype=CDTYPE),    # (|00> + |11>)/sqrt2
    "PHI_MINUS": np.array([_S, 0, 0, -_S], dtype=CDTYPE),  # (|00> - |11>)/sqrt2
    "PSI_PLUS": np.array([0, _S, _S, 0], dtype=CDTYPE),    # (|01> + |10>)/sqrt2
    "PSI_MINUS": np.array([0, _S, -_S, 0], dtype=CDTYPE),  # (|01> - |10>)/sqrt2
}
for _v in BELL_STATE_VECTORS.values():
    _v.setflags(write=False)


def bell_state_vector(state_type: str) -> np.ndarray:
    key = state_type.upper()
    if key not in BELL_STATE_VECTORS:
        raise ValueError(f"unknown Bell state {state_type!r}; available: {tuple(BELL_STATE_VECTORS)}")
    return BELL_STATE_VECTORS[key].copy()


class BellSource:
    """Prepares identical, independent pairs. The state is deterministic: no RNG is needed here."""

    def __init__(self, state_type: str = "PHI_PLUS", werner_p: float = 0.0) -> None:
        psi = bell_state_vector(state_type)
        if not (0.0 <= float(werner_p) <= 1.0):
            raise ValueError("werner_p must lie in [0, 1]")
        self.state_type = state_type.upper()
        self.werner_p = float(werner_p)
        rho = np.outer(psi, psi.conj())
        rho = (1.0 - self.werner_p) * rho + self.werner_p * np.eye(4, dtype=CDTYPE) / 4.0
        rho.setflags(write=False)
        self._rho = rho
        QuantumState(rho)  # validate once

    def state_vector(self) -> np.ndarray:
        if self.werner_p:
            raise ValueError("a Werner state with p > 0 is mixed and has no state vector")
        return bell_state_vector(self.state_type)

    def create_pair(self) -> QuantumState:
        return QuantumState(self._rho.copy())

    def create_batch(self, count: int) -> QuantumState:
        return QuantumState(np.broadcast_to(self._rho, (int(count), 4, 4)), validate=False)

    def describe(self) -> dict:
        return {"state_type": self.state_type, "werner_p": self.werner_p}
