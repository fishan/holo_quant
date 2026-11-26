"""QHKC - Quantum Holographic Key Communication: binary key detection in a distributed entangled system.

Independent research line (branch ``qhkc-binary-key-experiment``), separate from stage 6. It reuses
the quantum core, HoloCube and statistics of stages 1-4 without modifying them. Exploratory only:
no preregistration, no lock, no confirmatory run. Documentation: docs/qhkc/.

Modules: keys (K0 / K1), operations (sources, Alice's instruments, Bob's measurements), view (Bob's
record + agreed protocol: the only decoder input), model (scenarios C0-C5, pair-stream and
register simulators), exact (exact laws, no-signalling control), decoders (Bob-local), controls,
leakage (audit), stats, experiments (exploratory runner); ``python -m holo_quant.qhkc``.
"""
