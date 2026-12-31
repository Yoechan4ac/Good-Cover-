"""Pointwise and storage metrics for the actual decoded payload."""

from __future__ import annotations

import math

import numpy as np

from .arrays import features
from .codec import compress, decompress, inspect


def quality(original, restored):
    x, y = features(original), features(restored)
    if x.shape != y.shape:
        raise ValueError(f"shape mismatch: {x.shape} vs {y.shape}")
    d = x.shape[-1]
    x, y = x.reshape(-1, d), y.reshape(-1, d)
    batch = max(1, 524288 // d)
    squared = absolute = norm = cosine = worst = 0.0
    valid = 0
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for i in range(0, len(x), batch):
            a = x[i : i + batch].astype(np.float64)
            b = y[i : i + batch].astype(np.float64)
            err = a - b
            squared += float((err * err).sum())
            absolute += float(np.abs(err).sum())
            worst = max(worst, float(np.abs(err).max()))
            na = np.einsum("ij,ij->i", a, a)
            norm += float(na.sum())
            den = np.sqrt(na) * np.linalg.norm(b, axis=1)
            good = den > 0
            dot = np.einsum("ij,ij->i", a, b)
            cosine += float(np.clip(dot[good] / den[good], -1, 1).sum())
            valid += int(good.sum())
    return dict(
        rmse=math.sqrt(squared / x.size),
        mae=absolute / x.size,
        max_abs=worst,
        relative_l2=math.sqrt(squared / norm) if norm else None,
        mean_cosine=cosine / valid if valid else None,
        cosine_rows=valid,
    )


def encode_checked(values, model, **kwargs):
    """Check decoded bytes, including rounding to the destination dtype, before publishing."""
    x = features(values)
    data = compress(x, model, **kwargs)
    info = inspect(data)
    restored = decompress(data, model if info.model_required else None, max_bytes=x.nbytes)
    result = quality(x, restored)
    if info.max_error is not None and result["max_abs"] > info.max_error:
        raise ValueError("verification failed: measured maximum error exceeds the specified bound")
    size = len(data)
    first = size + (len(model.to_bytes()) if info.model_required else 0)
    source = np.asarray(values)
    result.update(
        shape=x.shape,
        source_dtype=str(source.dtype),
        dtype=info.dtype,
        kind=model.decoder.kind,
        latent=info.latent,
        charts=info.charts,
        route=info.route,
        bits=info.bits,
        max_error=info.max_error,
        model_required=info.model_required,
        decoder_bytes=info.decoder_bytes,
        weight_bits=info.weight_bits,
        array_bytes=source.nbytes,
        decoded_bytes=x.nbytes,
        archive_bytes=size,
        bits_per_value=8 * size / x.size,
        compression_ratio=source.nbytes / size,
        ratio_vs_float32=4 * x.size / size,
        first_use_bytes=first,
        first_use_ratio=source.nbytes / first,
    )
    return data, result
