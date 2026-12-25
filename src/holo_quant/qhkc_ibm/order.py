"""In which order does the processor execute the runs of a job? A short job without the reset between runs: every run starts from what the previous one left.

    python -m holo_quant.qhkc_ibm.order submit PLAN     about 3 s of processor time, same device, qubits, number of circuits and pause as the plan
    python -m holo_quant.qhkc_ibm.order read PLAN

A qubit measured as 1 stays there (apart from decay). A random half of the circuits flips it, so (outcome xor flip) repeats the outcome of the run executed just before.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from . import __main__ as program

SHOTS = 50


def flips(plan: dict) -> np.ndarray:
    return np.random.default_rng(plan["seed"] % 2 ** 32).integers(0, 2, (len(plan["order"][0][0]), 2 * len(plan["paths"])))


def memory(bits: np.ndarray, flip: np.ndarray) -> dict:
    """bits, flip: [circuit, qubit, run], [circuit, qubit]. Correlation of the state found with the outcome of the supposed previous run."""
    start = bits ^ flip[..., None]
    line = {"one circuit after another": (start[..., 1:], bits[..., :-1]), "in turn, one run of each circuit": (start[1:], bits[:-1])}
    return {k: float(np.corrcoef(x.ravel(), y.ravel())[0, 1]) for k, (x, y) in line.items()}


def submit(name: str) -> None:
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit_ibm_runtime import SamplerV2

    folder, plan = program.load(name)
    if (folder / "order_job.json").exists():
        raise SystemExit("Проверочное задание уже отправлено.")
    s = program.service()
    left = program.free_seconds(s)
    rest = program.planning.seconds(len(plan["order"][0][0]), plan["shots"], plan["rep_delay"]) * 1.15 * len(plan["order"])
    print(f"осталось {left:.0f} с, весь план требует до {rest:.0f} с")
    backend, qubits, x = s.backend(plan["device"]), [q for p in plan["paths"] for q in (p[0], p[-1])], flips(plan)
    circuits = []
    for row in x:
        c = QuantumCircuit(QuantumRegister(backend.num_qubits, "q"), ClassicalRegister(len(qubits), "c"))
        for q, bit in zip(qubits, row):
            if bit:
                c.x(q)
        c.barrier(qubits)
        c.measure(qubits, range(len(qubits)))
        circuits.append(c)
    sampler = SamplerV2(mode=backend)
    sampler.options.execution.rep_delay = plan["rep_delay"]
    sampler.options.execution.init_qubits = False
    sampler.options.dynamical_decoupling.enable = False
    sampler.options.twirling.enable_gates = sampler.options.twirling.enable_measure = False
    sampler.options.max_execution_time = 15
    job = sampler.run(circuits, shots=SHOTS)
    (folder / "order_job.json").write_text(json.dumps({"id": job.job_id()}))
    print("проверочное задание:", job.job_id())


def read(name: str) -> None:
    folder, plan = program.load(name)
    job = program.service().job(json.loads((folder / "order_job.json").read_text())["id"])
    print(job.status())
    if str(job.status()) != "DONE":
        return
    answer = job.result()
    n = 2 * len(plan["paths"])
    bits = np.array([[(r.data.c.array[:, ::-1][:, q // 8] >> (q % 8)) & 1 for q in range(n)] for r in answer]).astype(int)
    out = {"seconds": job.usage(), "memory": memory(bits, flips(plan)), "metrics_ns": job.metrics().get("circuits_execution_time_ns")}
    (folder / "order_result.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    np.savez_compressed(folder / "order_runs.npz", bits=bits.astype(np.uint8))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"submit": submit, "read": read}[sys.argv[1]](sys.argv[2])
