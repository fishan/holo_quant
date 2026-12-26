"""Journal of an experiment: everything needed to repeat the analysis, explain a signal or publish it.

    python -m holo_quant.qhkc_ibm.journal check NAME_OR_FOLDER     export NAME --out FOLDER

``journal.jsonl`` gets one line per event (plan, sending, sent, received, result) and nothing is ever changed in it: every line holds the SHA-256 of the previous one and of the files it speaks of.
Kept with it: the exact circuit (QPY) and its parameters, the settings of the job, the state of every qubit at the time of sending and of running, versions of the programs, the raw records of
every single measurement. Rules first: nothing is sent while the code of the experiment differs from the last commit.

Nothing private goes into the journal: numbers of jobs at IBM, the account and paths of the computer stay out, so it can be published as it is.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np

NAME, CODE = "journal.jsonl", Path(__file__).resolve().parent
PRIVATE = ("jobs.json", "order_job.json")                                                     # hold the numbers of jobs at IBM


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seal(line: dict) -> str:
    return hashlib.sha256(json.dumps({k: v for k, v in line.items() if k != "sha256"}, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def plain(x):
    """Values that JSON can hold"""
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, datetime):
        return x.isoformat()
    return x if x is None or isinstance(x, (bool, int, float, str)) else str(x)


def lines(folder: Path) -> list[dict]:
    f = Path(folder) / NAME
    return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()] if f.exists() else []


def git(*command: str) -> str:
    return subprocess.run(["git", *command], cwd=CODE, capture_output=True, text=True, encoding="utf-8", check=True).stdout.strip()


def code() -> dict:
    """Commit of the program, and files of the experiment that differ from it"""
    try:
        return {"commit": git("rev-parse", "HEAD"), "changed": [x[3:].strip() for x in git("status", "--porcelain", "--", ".", "../qhkc_iqm").splitlines()]}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "changed": []}


def versions() -> dict:
    out = {"python": sys.version.split()[0]}
    for name in ("numpy", "qiskit", "qiskit-ibm-runtime", "qiskit-aer", "iqm-client"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return out


def write(folder: Path, event: str, files=(), **facts) -> dict:
    folder, before = Path(folder), lines(folder)
    line = {"number": len(before), "time": datetime.now(timezone.utc).isoformat(), "event": event, "code": code(), "versions": versions(), "files": {f: sha(folder / f) for f in files}, "facts": plain(facts),
            "previous": before[-1]["sha256"] if before else None}
    line["sha256"] = seal(line)
    with open(folder / NAME, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")
    return line


def check(folder: Path) -> list[str]:
    """Problems found; an empty list means that nothing was changed afterwards."""
    folder, out, previous, last = Path(folder), [], None, {}
    for i, line in enumerate(lines(folder)):
        if line["number"] != i or line["previous"] != previous or seal(line) != line["sha256"]:
            out.append(f"запись {i} изменена или стоит не на своём месте")
        previous = line["sha256"]
        last.update(line["files"])
    for f, h in last.items():
        if not (folder / f).exists():
            out.append(f"нет файла {f}")
        elif sha(folder / f) != h:
            out.append(f"файл {f} изменён")
    return out if previous else ["журнала нет"]


# ====================================================================== events of a run
def committed() -> None:
    changed = code()["changed"]
    if changed:
        raise SystemExit("Правила опыта ещё не сохранены в git, ничего не отправлено: " + ", ".join(changed))


def state(properties, file: Path) -> dict:
    """The whole calibration of the processor goes to a file; a short summary is returned."""
    if properties is None:
        return {"calibration": None}
    body = plain(properties.to_dict())
    file.write_bytes(gzip.compress(json.dumps(body, sort_keys=True).encode(), mtime=0))
    return {"calibration": body.get("last_update_date"), "qubits": len(body.get("qubits", []))}


def before_sending(folder: Path, key: str, backend, circuits, table, options, shots: int) -> None:
    """Called before every job. An error here stops the sending: nothing has been spent yet."""
    from qiskit import qpy

    folder, files = Path(folder), [f"circuits_{key}.qpy.gz"]
    with gzip.open(folder / files[0], "wb") as f:
        qpy.dump(circuits, f)
    if table is not None:
        files.append(f"parameters_{key}.npz")
        np.savez_compressed(folder / files[-1], names=np.array([p.name for p in circuits.parameters]), values=np.asarray(table))
    facts = state(backend.properties(refresh=True), folder / f"calibration_sending_{key}.json.gz")
    if facts["calibration"]:
        files.append(f"calibration_sending_{key}.json.gz")
    write(folder, "sending", files, job=key, device=backend.name, processor=getattr(backend, "processor_type", None), shots=shots, options=options, state=facts)


def received(folder: Path, key: str, job, files, **facts) -> None:
    """Called after the raw records have been saved. An error here must not stop anything: the records are safe."""
    folder, files = Path(folder), list(files)
    try:
        name = f"calibration_running_{key}.json.gz"
        facts["state"] = state(job.properties(), folder / name)
        if facts["state"]["calibration"]:
            files.append(name)
        m = job.metrics()
        facts["ibm"] = {k: m[k] for k in ("timestamps", "usage", "circuits_execution_time_ns", "executions", "num_circuits", "num_qubits", "qiskit_version") if k in m}
    except Exception as e:                                                                     # noqa: BLE001
        facts["not recorded"] = type(e).__name__
    write(folder, "received", files, job=key, **facts)


# ====================================================================== publication
def export(folder: Path, out: Path) -> list[str]:
    """Copy of everything the journal speaks of, without the numbers of jobs"""
    folder, out = Path(folder), Path(out)
    problems = check(folder)
    if problems:
        raise SystemExit("Журнал не сходится: " + "; ".join(problems))
    names = sorted({f for line in lines(folder) for f in line["files"]} - set(PRIVATE)) + [NAME]
    out.mkdir(parents=True, exist_ok=False)
    for f in names:
        shutil.copyfile(folder / f, out / f)
    (out / ".gitattributes").write_text("* -text\n", encoding="utf-8", newline="\n")             # git must not touch the line ends: the checksums would change
    return names


def main() -> None:
    from . import __main__ as program

    p = argparse.ArgumentParser(prog="holo_quant.qhkc_ibm.journal", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("check", "export"))
    p.add_argument("name")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    folder = Path(a.name) if (Path(a.name) / NAME).exists() else program.ROOT / a.name            # a published copy or an own experiment
    if a.command == "check":
        for line in lines(folder):
            print(f"{line['number']:>3}  {line['time'][:19]}  {line['event']:<9} {line['facts'].get('job', '')}  файлов {len(line['files'])}")
        problems = check(folder)
        print("Журнал цел, файлы не менялись." if not problems else "\n".join(problems))
        raise SystemExit(bool(problems))
    if a.out is None:
        p.error("нужно --out")
    print("\n".join(export(folder, a.out)))


if __name__ == "__main__":
    main()
