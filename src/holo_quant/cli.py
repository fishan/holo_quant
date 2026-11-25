"""Command line: ``python -m holo_quant run A B C D --seed 42``."""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from .config import ENCODING_PRESETS, EncoderConfig, ExperimentConfig, QuantumConfig
from .encoding.pipeline import encode_run, read_manifest
from .encoding.vector_encoder import QuantumVectorEncoder
from .experiments.runner import EXPERIMENTS, run_experiments


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="holo_quant", description="Quantum Holographic Communication experiments")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run experiments and save datasets + reports")
    run.add_argument("experiments", nargs="*", default=["all"], help="A B C D or 'all'")
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--pairs", type=int, default=None, help="pairs per series (A, B, D)")
    run.add_argument("--pairs-per-noise-point", type=int, default=None, help="pairs per series in C")
    run.add_argument("--engine", choices=["local", "causal"], default=None)
    run.add_argument("--design", choices=["per_pair", "blocks"], default=None)
    run.add_argument("--block-size", type=int, default=None)
    run.add_argument("--alpha", type=float, default=None)
    run.add_argument("--out", default=None, help="output root directory (default: datasets)")
    run.add_argument("--no-save", action="store_true")
    run.add_argument("--no-diagnostics", action="store_true", help="do not store simulator diagnostics")
    run.add_argument("--encode", action="store_true", help="also encode the 'main' series (A, B) into vectors")
    add_encoder_arguments(run)

    enc = sub.add_parser("encode", help="encode Bob's observations of a saved run into 16384-dim vectors")
    enc.add_argument("run_dirs", nargs="+", help="datasets/raw/<run_id> directories")
    enc.add_argument("--series", nargs="+", default=["main"], help="series names or 'all'")
    add_encoder_arguments(enc)

    pre = sub.add_parser("prereg", help="freeze the preregistration or show its status")
    pre.add_argument("action", choices=["freeze", "status"])
    pre.add_argument("--file", default="preregistration.yaml")

    dec = sub.add_parser("decode", help="stage 4: preregistered decoding experiments E0-E4")
    dec.add_argument("--prereg", default="preregistration.yaml")
    dec.add_argument("--families", nargs="+", default=None, help="subset of E0_stored E1_unconditional ...")
    dec.add_argument("--exploratory", action="store_true", help="allow a run without / against a modified frozen preregistration")
    dec.add_argument("--quick", nargs=2, type=int, metavar=("N_TRAIN", "N_TEST"), default=None,
                     help="small development variant with shifted seeds (always exploratory)")
    dec.add_argument("--out", default="datasets", help="data root (stored datasets are read from here, results written here)")
    dec.add_argument("--no-save", action="store_true")

    rep = sub.add_parser("report", help="rebuild decoding_report.md and figures from decoding_report.json")
    rep.add_argument("results_dir")
    return parser


def run_prereg(args: argparse.Namespace) -> int:
    from .experiments.preregistration import Preregistration, PreregistrationError, freeze

    if args.action == "freeze":
        try:
            lock = freeze(args.file)
        except PreregistrationError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(f"frozen {lock['file']}: sha256 {lock['sha256']} at {lock['frozen_at_utc']}")
        return 0
    prereg = Preregistration.load(args.file, allow_exploratory=True)
    print(f"{args.file}: {prereg.status} (sha256 {prereg.sha256[:16]}); {'; '.join(prereg.notes)}")
    return 0


def run_decode(args: argparse.Namespace) -> int:
    from .experiments.exp_e_decoding import DecodingExperiment
    from .experiments.preregistration import Preregistration, PreregistrationError

    try:
        prereg = Preregistration.load(args.prereg, allow_exploratory=args.exploratory or args.quick is not None)
    except PreregistrationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.quick is not None:
        prereg = prereg.quick(*args.quick)
    report = DecodingExperiment(prereg, output_root=args.out, save=not args.no_save, families=args.families).run()
    decision = report["decision"]
    print(f"decision: {decision['outcome']}")
    for key, check in report.get("validity", {}).items():
        print(f"    {'ok  ' if check['passed'] else 'FAIL'} {key}")
    return 0


def run_report(args: argparse.Namespace) -> int:
    import json

    from .analysis.report import write_report

    results_dir = Path(args.results_dir)
    report = json.loads((results_dir / "decoding_report.json").read_text(encoding="utf-8"))
    for key, path in write_report(report, results_dir).items():
        print(f"{key}: {path}")
    return 0


def add_encoder_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--window", type=int, default=None, help="window size W (default 250)")
    p.add_argument("--preset", choices=list(ENCODING_PRESETS), default="hybrid")
    p.add_argument("--dimension", type=int, default=None)
    p.add_argument("--codebook-seed", type=int, default=None)
    p.add_argument("--dtype", choices=["complex64", "complex128"], default=None)
    p.add_argument("--encoded-out", default=None, help="output root (default: <out>/encoded or datasets/encoded)")


def encoder_from_args(args: argparse.Namespace, default_window: int | None = None) -> QuantumVectorEncoder:
    kwargs = {} if default_window is None else {"window_size": default_window}
    for arg, key in (("window", "window_size"), ("dimension", "dimension"), ("codebook_seed", "codebook_seed"), ("dtype", "dtype")):
        value = getattr(args, arg, None)
        if value is not None:
            kwargs[key] = value
    return QuantumVectorEncoder(EncoderConfig.preset(getattr(args, "preset", "hybrid"), **kwargs))


def _encode_and_report(run_dir: Path, series, encoder: QuantumVectorEncoder, output_root: Path) -> None:
    for name, target in encode_run(run_dir, series=series, encoder=encoder, output_root=output_root).items():
        manifest = read_manifest(target)
        print(f"    encoded {name}: {manifest['n_windows']} windows x {manifest['dimension']} -> {target}")


def config_from_args(args: argparse.Namespace) -> ExperimentConfig:
    qc_kwargs = {"seed": args.seed}
    if args.pairs is not None:
        qc_kwargs["n_pairs"] = args.pairs
    if args.engine is not None:
        qc_kwargs["engine"] = args.engine
    cfg_kwargs = {"quantum": replace(QuantumConfig(), **qc_kwargs)}
    for arg, key in (("pairs_per_noise_point", "pairs_per_noise_point"), ("design", "design"),
                     ("block_size", "block_size"), ("alpha", "alpha"), ("out", "output_dir")):
        value = getattr(args, arg)
        if value is not None:
            cfg_kwargs[key] = value
    if args.no_diagnostics:
        cfg_kwargs["save_diagnostics"] = False
    return ExperimentConfig(**cfg_kwargs)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "prereg":
        return run_prereg(args)
    if args.command == "decode":
        return run_decode(args)
    if args.command == "report":
        return run_report(args)
    if args.command == "encode":
        encoder = encoder_from_args(args)
        root = Path(args.encoded_out or "datasets/encoded")
        print(f"encoder {encoder.encoder_hash}: blocks {list(encoder.layout.names)}")
        for run_dir in args.run_dirs:
            print(f"[{Path(run_dir).name}]")
            _encode_and_report(Path(run_dir), args.series, encoder, root)
        return 0
    keys = list(EXPERIMENTS) if (not args.experiments or "all" in args.experiments) else [k.upper() for k in args.experiments]
    unknown = [k for k in keys if k not in EXPERIMENTS]
    if unknown:
        print(f"unknown experiments: {unknown}; available: {list(EXPERIMENTS)}", file=sys.stderr)
        return 2
    config = config_from_args(args)
    all_passed = True
    for result, paths in run_experiments(keys, config, save=not args.no_save):
        status = "PASSED" if result.validation.passed else "FAILED"
        all_passed &= result.validation.passed
        print(f"[{status}] {result.name}  ({result.runtime_s:.1f} s)  run_id={result.run_id}")
        for check in result.validation.checks:
            mark = "ok  " if check.passed else "FAIL"
            print(f"    {mark} {check.name}: {check.summary}")
        if paths:
            print(f"    raw:     {paths['raw']}")
            print(f"    results: {paths['results']}")
            if args.encode and "main" in result.batches:
                root = Path(args.encoded_out or Path(config.output_dir) / "encoded")
                # windows coincide with Alice's message blocks unless a window size is given explicitly
                encoder = encoder_from_args(args, default_window=config.block_size)
                _encode_and_report(Path(paths["raw"]), ["main"], encoder, root)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
