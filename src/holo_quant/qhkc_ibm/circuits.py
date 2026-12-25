"""Circuits of the experiment in the native gates of the Heron processors (rz, sx, x, cz) on physical qubits; nothing is left to the transpiler."""
from __future__ import annotations

from math import pi

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from . import plan as planning

ANGLE_A, ANGLE_B = (0.0, pi / 2), (-pi / 4, pi / 4)                                       # E(a, b) = -cos(A + B): CHSH value 2 sqrt 2


def h(c, q):
    c.rz(pi / 2, q)
    c.sx(q)
    c.rz(pi / 2, q)


def cx(c, a, b):
    h(c, b)
    c.cz(a, b)
    h(c, b)


def share(c, path, entangled: bool) -> None:
    """Bell pair in the middle of the chain, both halves moved to its ends. Without the first pulse on the source all CNOTs act on |0>."""
    m = len(path) // 2
    if entangled:
        h(c, path[m])
    cx(c, path[m], path[m + 1])
    for x, y in [*zip(path[m + 1:], path[m + 2:]), *zip(path[m::-1], path[m - 1::-1])]:     # the target is in |0>: two CNOTs move a state
        cx(c, x, y)
        cx(c, y, x)


def build(plan: dict, job: int, number: int, qubits: int) -> QuantumCircuit:
    c = QuantumCircuit(QuantumRegister(qubits, "q"), *(ClassicalRegister(2, f"c{g}") for g in range(len(plan["paths"]))))
    cells = [planning.cell(plan, job, number, g) for g in range(len(plan["paths"]))]
    used = [q for p in plan["paths"] for q in p]
    for path, (arm, _, _) in zip(plan["paths"], cells):
        share(c, path, arm in ("silent", "both"))
    c.barrier(used)
    for path, (arm, a, b) in zip(plan["paths"], cells):
        if arm == "calibration":
            for q, bit in ((path[0], a), (path[-1], b)):
                if bit:
                    c.x(q)
        else:
            c.rz(ANGLE_A[a], path[0])
            c.sx(path[0])
            c.rz(ANGLE_B[b], path[-1])
            c.sx(path[-1])
    c.barrier(used)
    for g, (path, (arm, _, _)) in enumerate(zip(plan["paths"], cells)):
        if arm in ("both", "calibration"):
            c.measure(path[0], c.cregs[g][0])
        c.measure(path[-1], c.cregs[g][1])
    return c
