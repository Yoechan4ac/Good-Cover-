"""Compress and reconstruct feature tensors. The last axis holds features."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from . import __version__
from .arrays import check_output, save_bytes
from .files import (
    compare_files,
    compress_file,
    decompress_file,
    export_file,
    inspect_file,
    train_file,
)


def parser():
    p = argparse.ArgumentParser(prog="goodcover", description=__doc__, allow_abbrev=False)
    p.add_argument("--version", action="version", version=__version__)
    commands = p.add_subparsers(dest="command", required=True)

    def command(name, func, help_text, *, output=None, header=False):
        sub = commands.add_parser(name, help=help_text, description=help_text, allow_abbrev=False)
        sub.set_defaults(func=func)
        sub.add_argument("source", type=Path, metavar="INPUT")
        if output:
            sub.add_argument("-o", "--out", type=Path, required=True, help=output)
            sub.add_argument("--force", action="store_true", help="replace existing output files")
        if header:
            sub.add_argument("--header", action="store_true", help="CSV starts with feature names")
        sub.add_argument("--report", type=Path, help="also write the complete JSON result here")
        return sub

    train = command(
        "train",
        train_file,
        "Learn a model from a CSV matrix or NPY tensor.",
        output="portable .gcm model",
        header=True,
    )
    train.add_argument(
        "--method",
        choices=("linear", "cae"),
        default="linear",
        help="local PCA (default) or the original PyTorch chart autoencoder",
    )
    train.add_argument("--latent", type=int, help="fix the code dimension instead of estimating it")
    train.add_argument(
        "--standardize", action="store_true", help="rescale each feature on train only"
    )
    train.add_argument("--charts", type=int, help="fixed initial chart count")
    train.add_argument("--neighbors", type=int)
    train.add_argument("--sample-limit", type=int, default=8192, help="training pool before split")
    train.add_argument("--seed", type=int, default=100)
    train.add_argument(
        "--bits", type=int, default=10, help="bit depth for validation and evaluation"
    )
    train.add_argument("--target", type=float, help="linear validation error target (default 0.10)")
    train.add_argument("--steps", type=int, help="CAE expert steps (default 480)")
    train.add_argument("--gate-steps", type=int, help="CAE gate steps (default 700)")
    train.add_argument("--hidden", type=int, help="CAE hidden width")

    enc = command(
        "compress",
        compress_file,
        "Encode and verify a CSV matrix or NPY tensor.",
        output="compressed .gcz file",
        header=True,
    )
    enc.add_argument("-m", "--model", type=Path, required=True, help=".gcm or trusted .pt")
    enc.add_argument(
        "--bits", type=int, default=10, help="2 to 16 bits per latent value (default 10)"
    )
    enc.add_argument(
        "--max-error", type=float, help="maximum absolute error per value in input units"
    )
    enc.add_argument("--route", choices=("auto", "gate", "best", "refine"), default="auto")
    enc.add_argument(
        "--external",
        action="store_false",
        dest="embed",
        help="omit decoder, require matching model at the receiver",
    )
    enc.add_argument("--require-smaller", action="store_true", help="reject non-shrinking archives")
    enc.add_argument(
        "--skip-npz",
        dest="compare_npz",
        action="store_false",
        help="omit the extra lossless compression measurement for large arrays",
    )

    dec = command(
        "decompress",
        decompress_file,
        "Restore a .gcz archive in the original units.",
        output=".npy tensor or .csv matrix",
    )
    dec.add_argument("-m", "--model", type=Path, help="matching model for an external archive")
    dec.add_argument("--max-mib", type=int, default=1024, help="decoded output size limit in MiB")
    command(
        "export",
        export_file,
        "Convert a trusted ChartAE checkpoint to numeric weights.",
        output=".gcm model",
    )
    command("inspect", inspect_file, "Inspect a .gcz archive or .gcm/.pt model.")
    cmp = command(
        "compare", compare_files, "Compare original and reconstructed arrays.", header=True
    )
    cmp.add_argument("restored", type=Path, metavar="RESTORED")
    commands.add_parser("gui", help="Open the Japanese desktop application.")
    return p


def main(argv=None):
    p = parser()
    args = vars(p.parse_args(argv))
    name = args.pop("command")
    if name == "gui":
        from .gui import main as desktop

        return desktop()
    task = args.pop("func")
    report = args.pop("report")
    source = args.pop("source")
    if name == "decompress":
        mib = args.pop("max_mib")
        if mib < 1:
            p.error("--max-mib must be positive")
        args["max_bytes"] = mib * 1024**2
    if name == "train":
        incompatible = (
            ("steps", "gate_steps", "hidden") if args["method"] == "linear" else ("target",)
        )
        if any(args[k] is not None for k in incompatible):
            p.error("option incompatible with the selected training method")
        args = {k: v for k, v in args.items() if v is not None}
    force = args.get("force", False)
    reserved = [source, args.get("model"), args.get("out"), args.get("restored")]
    try:
        if report:
            if report.suffix.lower() != ".json":
                p.error("--report requires a .json path")
            check_output(report, inputs=reserved, force=force)
        result = task(source, **args)
        text = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
        if report:
            save_bytes(report, (text + "\n").encode("utf-8"), inputs=reserved, force=force)
        print(text)
    except (
        ValueError,
        TypeError,
        OSError,
        ArithmeticError,
        EOFError,
        ImportError,
        RuntimeError,
        MemoryError,
        np.linalg.LinAlgError,
        csv.Error,
    ) as exc:
        print(f"goodcover: {exc or type(exc).__name__}", file=sys.stderr)
        return 1
    return 0
