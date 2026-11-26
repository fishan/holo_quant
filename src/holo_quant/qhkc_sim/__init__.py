"""QHKC-sim (v2): research platform for the physics of Alice -> entangled system -> Bob.

Runs alongside v1 (``holo_quant.quantum``, ``holo_quant.qhkc.model``), which is kept unchanged.
Design, formalisms, equations and plan: docs/qhkc_sim/. Nothing here enforces no-signalling or
any other expected result: such properties are computed and tested.
"""
from .space import Space
from .state import DensityMatrix, StateVector

__all__ = ["Space", "DensityMatrix", "StateVector"]
