"""Compare actual storage and distortion on validation data without writing archives.

Run from the source tree, e.g.
python -m examples.compare_settings validation.npy -m encoder.gcm --max-error 0.01
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from tempfile import SpooledTemporaryFile

import numpy as np

from goodcover import Model, encode_checked
from goodcover.arrays import atomic_output, read_array


def settings(x, model, *, columns=None, bits=(6, 8, 10, 12), limits=(), external=False):
    """Evaluate the file, including rounding and any requested residuals, at each setting."""
    for limit in (None, *limits):
        for depth in bits:
            _, result = encode_checked(
                x, model, bits=depth, columns=columns, max_error=limit, embed=not external
            )
            yield dict(
                model=model.decoder.kind,
                bits=depth,
                max_error=limit,
                array_bytes=x.nbytes,
                archive_bytes=result["archive_bytes"],
                decoder_bytes=result["decoder_bytes"],
                ratio=result["compression_ratio"],
                rmse=result["rmse"],
                max_abs=result["max_abs"],
                relative_l2=result["relative_l2"],
                mean_cosine=result["mean_cosine"],
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("validation", type=Path)
    p.add_argument("-m", "--model", type=Path, required=True)
    p.add_argument("--header", action="store_true")
    p.add_argument("--bits", type=int, nargs="+", default=[6, 8, 10, 12])
    p.add_argument(
        "--max-error",
        type=float,
        nargs="+",
        default=[],
        help="also measure each of these absolute limits in input units",
    )
    p.add_argument("--external", action="store_true", help="assume the receiver has this model")
    p.add_argument("--out", type=Path, help="write the numerical results as CSV")
    args = p.parse_args()
    if args.out and args.out.suffix.lower() != ".csv":
        p.error("expected a .csv output")
    x, columns = read_array(args.validation, header=args.header)
    model = Model.load(args.model)
    with SpooledTemporaryFile(max_size=4 * 1024**2) as f:
        np.savez_compressed(f, data=x)
        npz = f.tell()
    print(f"Raw {x.nbytes:,} B    Lossless NPZ {npz:,} B")
    print("Bits    Limit    Archive B    Ratio    First use    RMSE          Max abs       Rel L2")
    model_bytes = args.model.stat().st_size if args.external else 0
    rows = []
    for row in settings(
        x,
        model,
        columns=columns,
        bits=args.bits,
        limits=args.max_error,
        external=args.external,
    ):
        size = row["archive_bytes"]
        first = x.nbytes / (size + model_bytes)
        row.update(external_bytes=model_bytes, first_use_ratio=first, npz_bytes=npz)
        rows.append(row)
        limit = "none" if row["max_error"] is None else f"{row['max_error']:.4g}"
        rel = "n/a" if row["relative_l2"] is None else f"{row['relative_l2']:.3%}"
        print(
            f"{row['bits']:>4} {limit:>8} {size:>12,} {row['ratio']:>7.2f}x {first:>10.2f}x"
            f" {row['rmse']:>12.5g} {row['max_abs']:>16.5g} {rel:>11}"
        )
    if args.out:
        with atomic_output(args.out, inputs=(args.model, args.validation)) as tmp:
            with tmp.open("w", encoding="utf-8", newline="") as out:
                writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)


if __name__ == "__main__":
    main()
