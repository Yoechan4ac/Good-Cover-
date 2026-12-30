"""Shared file operations for CLI and desktop use. No file is overwritten by default."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from tempfile import SpooledTemporaryFile

import numpy as np

from ._binary import read_limited
from .arrays import check_output, read_array, save_bytes, write_array
from .codec import DEFAULT_MAX_BYTES, decompress, inspect
from .metrics import encode_checked, quality
from .model import Model
from .training import fit


def _destination(out, extension, force, *inputs):
    if Path(out).suffix.lower() != extension:
        raise ValueError(f"output must use {extension}")
    return check_output(out, inputs=inputs, force=force)


def train_file(source, out, *, header=False, force=False, **kwargs):
    output = _destination(out, ".gcm", force, source)
    x, columns = read_array(source, header=header)
    model, stats = fit(x, columns=columns, **kwargs)
    save_bytes(output, model.to_bytes(), inputs=(source,), force=force)
    return stats


def export_file(source, out, *, force=False):
    output = _destination(out, ".gcm", force, source)
    model = Model.load(source)
    data = model.to_bytes()
    Model.from_bytes(data)
    save_bytes(output, data, inputs=(source,), force=force)
    return describe_model(model, len(data))


def compress_file(
    source,
    out,
    model,
    *,
    header=False,
    force=False,
    require_smaller=False,
    compare_npz=True,
    **kwargs,
):
    output = _destination(out, ".gcz", force, source, model)
    x, columns = read_array(source, header=header)
    fitted = Model.load(model)
    data, stats = encode_checked(x, fitted, columns=columns, **kwargs)
    size = Path(source).stat().st_size
    external = Path(model).stat().st_size if stats["model_required"] else 0
    total = len(data) + external
    stats.update(
        input_file_bytes=size,
        input_file_ratio=size / len(data),
        first_use_bytes=total,
        first_use_ratio=x.nbytes / total,
    )
    stats["warnings"] = []
    if compare_npz:
        # Measure a real lossless NumPy archive of the same array, including its header.
        with SpooledTemporaryFile(max_size=4 * 1024**2) as file:
            np.savez_compressed(file, data=x)
            stats["lossless_npz_bytes"] = file.tell()
        if stats["lossless_npz_bytes"] <= len(data):
            stats["warnings"].append("A lossless NPZ of the array is no larger than the archive.")
    if x.dtype.kind in "iu":
        stats["warnings"].append("Integer input is reconstructed as floating-point values.")
    if stats["relative_l2"] is not None and stats["relative_l2"] > 0.10:
        stats["warnings"].append(
            "Relative L2 error exceeds 10%. Check model fit or specify max_error."
        )
    if fitted.columns is not None and columns is None:
        stats["warnings"].append("Unlabeled array. Verify that columns are in training order.")
    if len(data) >= min(size, x.nbytes):
        if require_smaller:
            raise ValueError("archive would not be smaller than both the input and raw array")
        stats["warnings"].append("Archive is at least as large as the input file or raw array.")
    if stats["model_required"]:
        stats["warnings"].append("External model required. Retain the matching decoder.")
    if stats["decoded_bytes"] > DEFAULT_MAX_BYTES:
        stats["warnings"].append("Large output. Set --max-mib when decoding.")
    save_bytes(output, data, force=force, inputs=(source, model))
    return stats


def decompress_file(source, out, model=None, *, force=False, max_bytes=DEFAULT_MAX_BYTES):
    output = check_output(out, inputs=(source, model), force=force)
    data = read_limited(source, max_bytes + 256 * 1024**2)
    info = inspect(data)
    fitted = Model.load(model) if model is not None else None
    x = decompress(data, fitted, max_bytes=max_bytes)
    write_array(output, x, info.columns, force=force, inputs=(source, model))
    return dict(
        shape=x.shape,
        dtype=str(x.dtype),
        archive_bytes=len(data),
        output_file_bytes=output.stat().st_size,
        model_required=info.model_required,
    )


def describe_model(model, size):
    d = model.decoder
    return dict(
        kind=d.kind,
        features=d.dim,
        charts=d.charts,
        latent=d.latent,
        hidden=d.hidden,
        model_bytes=size,
        decoder_bytes=len(d.to_bytes()),
        decoder_id=d.identity.hex(),
        columns=model.columns,
    )


def inspect_file(source):
    path = Path(source)
    if path.suffix.lower() in (".pt", ".gcm"):
        return describe_model(Model.load(path), path.stat().st_size)
    info = inspect(read_limited(source, DEFAULT_MAX_BYTES + 256 * 1024**2))
    return dict(
        **asdict(info),
        model_required=info.model_required,
        array_bytes=info.array_bytes,
        compression_ratio=info.array_bytes / info.archive_bytes,
    )


def compare_files(original, restored, *, header=False):
    a, cols = read_array(original, header=header)
    b, new_cols = read_array(restored, header=header and Path(restored).suffix.lower() == ".csv")
    if new_cols is not None and cols != new_cols:
        raise ValueError("CSV feature names or order changed")
    return dict(shape=a.shape, **quality(a, b))
