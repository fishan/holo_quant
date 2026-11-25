"""Stage 2: encoding of Bob's observation windows into 16384-dimensional complex vectors."""
from .base import DEFAULT_DIMENSION, EncodedBatch, WindowEncoder, require_bob_observation
from .fft_encoder import FFTEncoder
from .hrr_encoder import HRRCodebook
from .layout import BlockLayout
from .phase_encoder import PhaseEncoder
from .pipeline import encode_run, load_encoded, save_encoded
from .vector_encoder import QuantumVectorEncoder
from .windows import WindowArrays, split_windows, stack_windows, window_arrays_from_observation

__all__ = [
    "DEFAULT_DIMENSION",
    "BlockLayout",
    "EncodedBatch",
    "FFTEncoder",
    "HRRCodebook",
    "PhaseEncoder",
    "QuantumVectorEncoder",
    "WindowArrays",
    "WindowEncoder",
    "encode_run",
    "load_encoded",
    "require_bob_observation",
    "save_encoded",
    "split_windows",
    "stack_windows",
    "window_arrays_from_observation",
]
