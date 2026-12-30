"""Feature tensors and non-destructive file I/O."""

from __future__ import annotations

import csv
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np


def features(values, *, preserve_int=False):
    """Keep leading axes. Each vector lives on the last axis."""
    x = np.asarray(values)
    if not 1 <= x.ndim <= 32 or not x.size:
        raise ValueError("expected a nonempty feature array with 1 to 32 axes")
    if x.dtype.kind in "iu":
        if int(x.min()) < -(2**53) or int(x.max()) > 2**53:
            raise ValueError("integers outside the exact float64 range are unsupported")
        if preserve_int:
            return x
        x = x.astype(np.float64)
    if x.dtype.kind != "f" or x.itemsize not in (2, 4, 8):
        raise ValueError("expected real float16/32/64 or integer coordinates")
    parts = x.reshape(-1, x.shape[-1])
    step = max(1, 1048576 // x.shape[-1])
    for i in range(0, len(parts), step):
        if not np.isfinite(parts[i : i + step]).all():
            raise ValueError("NaN or infinity in input, clean missing values first")
    return x


def check_columns(columns, dim):
    if columns is not None and (
        not isinstance(columns, (tuple, list))
        or len(columns) != dim
        or not all(isinstance(name, str) and name.strip() for name in columns)
        or len(set(columns)) != dim
        or any("\n" in name or "\r" in name or "\0" in name for name in columns)
    ):
        raise ValueError("expected one unique nonempty CSV column name per feature")
    return tuple(columns) if columns is not None else None


def read_array(path, *, header=False):
    path = Path(path)
    columns = None
    if path.suffix.lower() == ".npy":
        if header:
            raise ValueError("--header only applies to CSV")
        x = np.load(path, mmap_mode="r", allow_pickle=False)
        if not isinstance(x, np.ndarray):
            if hasattr(x, "close"):
                x.close()
            raise ValueError("expected a single numeric .npy array")
    elif path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            if header:
                columns = next(csv.reader(f, strict=True), [])
            x = np.loadtxt(f, delimiter=",", ndmin=2, comments=None, quotechar='"')
    else:
        raise ValueError("use a .npy array or a numeric .csv file")
    x = features(x, preserve_int=True)
    return x, check_columns(columns, x.shape[-1])


def check_output(path, *, inputs=(), force=False):
    path = Path(path)
    if path.is_symlink() or any(
        path.resolve() == Path(src).resolve()
        or (path.exists() and Path(src).exists() and path.samefile(src))
        for src in inputs
        if src is not None
    ):
        raise ValueError(f"refusing to replace an input or symbolic link: {path}")
    if path.exists() and (not force or not path.is_file()):
        raise FileExistsError(f"output already exists: {path} (choose a new path or --force)")
    return path


@contextmanager
def atomic_output(path, *, force=False, inputs=()):
    """Publish only finished files. Exclusive linking also closes the check/write race."""
    path = check_output(path, inputs=inputs, force=force)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        yield tmp
        if force:
            os.replace(tmp, path)
        else:
            try:
                os.link(tmp, path)
            except FileExistsError:
                raise
            except OSError:
                # FAT, exFAT and some network drives do not support hard links.
                import shutil

                with tmp.open("rb") as source, path.open("xb") as dest:
                    try:
                        shutil.copyfileobj(source, dest)
                        dest.flush()
                    except BaseException:
                        dest.close()
                        path.unlink(missing_ok=True)
                        raise
    finally:
        tmp.unlink(missing_ok=True)


def save_bytes(path, data, **kwargs):
    with atomic_output(path, **kwargs) as tmp:
        tmp.write_bytes(data)


def write_array(path, x, columns=None, **kwargs):
    suffix = Path(path).suffix.lower()
    if suffix not in (".npy", ".csv"):
        raise ValueError("use .npy or .csv for decoded coordinates")
    if suffix == ".csv" and x.ndim != 2:
        raise ValueError("CSV requires a matrix, use .npy to preserve tensor shape")
    with atomic_output(path, **kwargs) as tmp:
        if suffix == ".npy":
            with tmp.open("wb") as f:
                np.save(f, x, allow_pickle=False)
        else:
            with tmp.open("w", encoding="utf-8", newline="") as f:
                if columns is not None:
                    csv.writer(f).writerow(check_columns(columns, x.shape[1]))
                np.savetxt(f, x, delimiter=",", fmt="%.17g")
