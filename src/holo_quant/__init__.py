"""holo_quant — Quantum Holographic Communication research framework.

Layers (each with its own interface, no monolith):

* ``quantum``     – entangled pairs, Alice's local operations, Bob's measurements, noise.
* ``classical``   – local-hidden-variable control sources with predefined correlations.
* ``data``        – strictly separated containers: BobObservation / GroundTruth / Diagnostics.
* ``analysis``    – statistics, information measures, physical validation.
* ``experiments`` – scenarios A (local ops), B (steering), C (noise), D (classical control).
* ``encoding``    – (stage 2) Bob's observations -> 16384-dim vectors.
* ``holographic`` – (stage 3) HoloEngine + two independent HoloCubes.
"""

__version__ = "0.1.0"
