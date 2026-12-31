"""GCZ1. Quantized chart codes, optional bounded residuals and an optional decoder."""

from __future__ import annotations

import json
import math
import struct
import zlib
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from ._binary import FormatError, Reader, inflate, seal, unseal
from .arrays import check_columns, features
from .model import MAX_CHARTS, MAX_FEATURES, MAX_MODEL_BYTES, Decoder, Model

_HEADER = "<4s4Bd3H2I"
_ROUTES = ("auto", "best", "gate", "refine")
_MAX_LABEL_BYTES = 1024**2
DEFAULT_MAX_BYTES = 1024**3


@dataclass(frozen=True)
class Archive:
    shape: tuple
    dtype: str
    bits: int
    route: str
    max_error: float | None
    columns: tuple | None
    charts: int
    latent: int
    hidden: int
    decoder_id: str
    decoder_bytes: int
    archive_bytes: int
    weight_bits: int

    @property
    def model_required(self):
        return self.decoder_bytes == 0

    @property
    def array_bytes(self):
        return math.prod(self.shape) * np.dtype(self.dtype).itemsize

    @property
    def rows(self):
        return math.prod(self.shape[:-1])


def _block_size(d, hidden):
    # This formula is part of the GCZ1 format. It bounds temporary feature matrices.
    return min(16384, 1048576 // max(d, hidden))


def _pack(q, bits):
    if not bits:
        return b""
    values = np.ascontiguousarray(q.T, dtype=np.uint32).ravel()
    planes = b"".join(
        np.packbits((values >> shift) & 1, bitorder="little").tobytes() for shift in range(bits)
    )
    compressed = zlib.compress(planes, level=5)
    data = compressed if len(compressed) < len(planes) else planes
    return struct.pack("<I", len(data)) + data


def _unpack(reader, n, dim, bits):
    if bits == 0:
        return np.zeros((n, dim), dtype=np.uint32)
    (length,) = reader.unpack("<I")
    plane_bytes = (n * dim + 7) // 8
    capacity = bits * plane_bytes
    if not 0 < length <= capacity:
        raise FormatError("invalid bit-plane length")
    data = reader.take(length)
    if length < capacity:
        data = inflate(data, capacity)
    planes = np.frombuffer(data, np.uint8).reshape(bits, plane_bytes)
    q = np.zeros(n * dim, dtype=np.uint32)
    for plane in planes[::-1]:
        q <<= 1
        q |= np.unpackbits(plane, count=len(q), bitorder="little")
    return q.reshape(dim, n).T


def _quantize(z, bits):
    levels = (1 << bits) - 1
    low = z.min(0)
    step = (z.max(0) - low) / levels
    q = np.rint((z - low) / np.where(step > 0, step, 1.0))
    if not np.isfinite(q).all():
        raise ValueError("non-finite latent coordinates, check the model and input scale")
    return q.clip(0, levels).astype(np.uint32), low, step


def _correction(x, predicted, tolerance):
    """Use a signed lattice only when the quantized model misses the requested bound."""
    if np.max(np.abs(x - predicted.astype(x.dtype).astype(np.float64))) <= tolerance:
        return b"\x00"
    # A half step leaves room for rounding to the destination float16/32/64.
    for shift in (0, 1):
        unit = (2 - 2e-6) * tolerance / (1 << shift)
        if not unit or not math.isfinite(unit):
            break
        values = np.rint((x - predicted) / unit)
        if np.max(np.abs(values)) > 2**31 - 1:
            break
        check = (predicted + values * unit).astype(x.dtype)
        if np.max(np.abs(x.astype(np.float64) - check.astype(np.float64))) <= tolerance:
            signed = values.astype(np.int64)
            unsigned = ((signed << 1) ^ (signed >> 63)).astype(np.uint32)
            bits = int(unsigned.max()).bit_length()
            return bytes([bits | (shift << 7)]) + _pack(unsigned, bits)
    raise ValueError("max_error cannot be represented reliably, increase it or rescale the data")


def _restore(reader, dec, info, n):
    ids = _unpack(reader, n, 1, (dec.charts - 1).bit_length()).ravel()
    low, step = reader.array("<f8", 2, dec.latent)
    if (step < 0).any():
        raise FormatError("invalid quantization scale")
    q = _unpack(reader, n, dec.latent, info.bits)
    result = dec.decode(ids, q * step + low)
    if info.max_error is not None:
        (code,) = reader.unpack("<B")
        bits = code & 127
        if bits > 32 or code == 128:
            raise FormatError("invalid residual bit depth")
        if bits:
            unsigned = _unpack(reader, n, dec.dim, bits).astype(np.int64)
            signed = (unsigned >> 1) ^ -(unsigned & 1)
            result += signed * ((2 - 2e-6) * info.max_error / (1 << (code >> 7)))
    output = result.astype(info.dtype)
    if not np.isfinite(output).all():
        raise FormatError("non-finite reconstruction, check the feature range")
    return output


def compress(
    values, model: Model, *, bits=10, route="auto", max_error=None, embed=True, columns=None
):
    """Return a self-contained archive by default. Error limits are per scalar."""
    x = features(values)
    dec = model.decoder
    if x.shape[-1] != dec.dim:
        raise ValueError(f"model expects {dec.dim} features, received {x.shape[-1]}")
    if type(bits) is not int or not 2 <= bits <= 16:
        raise ValueError("bits must be an integer in [2, 16]")
    if route not in _ROUTES:
        raise ValueError("unknown routing mode")
    if max_error is not None and (not math.isfinite(max_error) or max_error <= 0):
        raise ValueError("max_error must be positive and finite")
    columns = check_columns(columns, dec.dim)
    if model.columns is not None and columns is not None and columns != model.columns:
        raise ValueError("CSV names or feature order do not match the training data")
    labels = json.dumps(columns, ensure_ascii=False).encode("utf-8") if columns else b""
    if len(labels) > _MAX_LABEL_BYTES:
        raise ValueError("CSV header exceeds 1 MiB")
    decoder = dec.to_bytes(compact=embed)
    if len(decoder) > MAX_MODEL_BYTES:
        raise ValueError("decoder exceeds 256 MiB")
    # Use exactly the receiver's rounded parameters, including for residual coding.
    receiver = Decoder.read(Reader(decoder)) if embed and max_error is not None else dec
    buf = bytearray(
        struct.pack(
            _HEADER,
            b"GCZ1",
            x.ndim,
            x.itemsize,
            bits,
            _ROUTES.index(route),
            max_error or 0,
            dec.charts,
            dec.latent,
            dec.hidden,
            len(decoder) if embed else 0,
            len(labels),
        )
    )
    buf += struct.pack(f"<{x.ndim}Q", *x.shape) + sha256(decoder).digest() + labels
    if embed:
        buf += decoder
    vectors = x.reshape(-1, dec.dim)
    batch = _block_size(dec.dim, dec.hidden)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for start in range(0, len(vectors), batch):
            part = vectors[start : start + batch]
            ids, z = model.encode(part, route=route)
            q, low, step = _quantize(z, bits)
            buf += _pack(ids, (dec.charts - 1).bit_length())
            buf += np.stack([low, step]).astype("<f8").tobytes()
            buf += _pack(q, bits)
            if max_error is not None:
                buf += _correction(part, receiver.decode(ids, q * step + low), max_error)
    return seal(bytes(buf))


def _open(data):
    reader = Reader(unseal(data, b"GCZ1"))
    _, rank, size, bits, route, tol, k, l, h, ndec, nlabels = reader.unpack(_HEADER)
    if not (
        1 <= rank <= 32
        and size in (2, 4, 8)
        and 2 <= bits <= 16
        and route < len(_ROUTES)
        and 0 <= tol < math.inf
        and 1 <= k <= MAX_CHARTS
        and ndec <= MAX_MODEL_BYTES
        and nlabels <= _MAX_LABEL_BYTES
    ):
        raise FormatError("invalid archive header")
    shape = reader.unpack(f"<{rank}Q")
    if not (min(shape) > 0 and 1 <= l <= shape[-1] <= MAX_FEATURES):
        raise FormatError("invalid feature dimensions")
    digest = reader.take(32).tobytes()
    labels = reader.take(nlabels).tobytes()
    try:
        columns = check_columns(json.loads(labels) if labels else None, shape[-1])
    except (ValueError, RecursionError) as exc:
        raise FormatError("invalid CSV names") from exc
    dec = None
    weight_bits = 32 if h else 16
    if ndec:
        content = reader.take(ndec)
        if content[:4] == b"GCH1":
            weight_bits = 16
        if sha256(content).digest() != digest:
            raise FormatError("decoder checksum mismatch")
        sub = Reader(content)
        dec = Decoder.read(sub)
        sub.finish()
        if (k, l, h, shape[-1]) != (dec.charts, dec.latent, dec.hidden, dec.dim):
            raise FormatError("decoder dimensions disagree with archive")
    info = Archive(
        shape,
        f"float{8 * size}",
        bits,
        _ROUTES[route],
        tol or None,
        columns,
        k,
        l,
        h,
        digest.hex(),
        ndec,
        len(data),
        weight_bits,
    )
    return reader, dec, info


def inspect(data) -> Archive:
    """Verify the file checksum and read its header without expanding the data."""
    return _open(data)[2]


def decompress(data, model: Model | None = None, *, max_bytes=DEFAULT_MAX_BYTES):
    """Reconstruct the original tensor layout. Verify a supplied model even if embedded."""
    reader, dec, info = _open(data)
    if model is not None:
        raw = model.decoder.to_bytes(compact=info.weight_bits == 16)
        if sha256(raw).hexdigest() != info.decoder_id:
            raise FormatError("wrong model for this archive (decoder mismatch)")
        if dec is None:
            dec = model.decoder
    if dec is None:
        raise FormatError("external model required, specify the original .gcm or .pt")
    if (info.charts, info.latent, info.hidden, info.shape[-1]) != (
        dec.charts,
        dec.latent,
        dec.hidden,
        dec.dim,
    ):
        raise FormatError("model dimensions disagree with archive")
    if info.array_bytes > max_bytes:
        raise FormatError(f"decoded array exceeds the {max_bytes:,}-byte output limit")
    batch = _block_size(dec.dim, dec.hidden)
    out = np.empty((info.rows, dec.dim), dtype=info.dtype)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for start in range(0, info.rows, batch):
            n = min(batch, info.rows - start)
            out[start : start + n] = _restore(reader, dec, info, n)
    reader.finish()
    return out.reshape(info.shape)
