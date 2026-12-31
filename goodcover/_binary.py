"""Length-delimited records for the numerical model and archive formats."""

from __future__ import annotations

import hmac
import struct
import zlib
from hashlib import sha256
from pathlib import Path

import numpy as np


class FormatError(ValueError):
    """A model or bitstream is corrupt, unsupported, or mismatched."""


def seal(body: bytes) -> bytes:
    return body + sha256(body).digest()


def unseal(data: bytes, magic: bytes) -> memoryview:
    view = memoryview(data).cast("B")
    if len(view) < len(magic) + 32 or view[: len(magic)] != magic:
        raise FormatError(f"expected {magic.decode()} file, check type and version")
    if not hmac.compare_digest(sha256(view[:-32]).digest(), view[-32:]):
        raise FormatError("checksum mismatch (damaged or truncated file)")
    return view[:-32]


class Reader:
    def __init__(self, data):
        self.buf = memoryview(data).cast("B")
        self.offset = 0

    def take(self, size):
        if size < 0 or size > len(self.buf) - self.offset:
            raise FormatError("truncated record")
        self.offset += size
        return self.buf[self.offset - size : self.offset]

    def unpack(self, layout):
        return struct.unpack(layout, self.take(struct.calcsize(layout)))

    def array(self, dtype, *shape):
        size = 1
        for dim in shape:
            size *= int(dim)
        buf = self.take(size * np.dtype(dtype).itemsize)
        return np.frombuffer(buf, dtype=dtype).reshape(shape)

    def finish(self):
        if self.offset != len(self.buf):
            raise FormatError("unexpected trailing data")


def inflate(buf, expected):
    """Bound both the compressed input and the decompressed output."""
    stream = zlib.decompressobj()
    try:
        result = stream.decompress(buf, expected + 1)
    except zlib.error as exc:
        raise FormatError("invalid compressed data") from exc
    if len(result) != expected or not stream.eof or stream.unused_data:
        raise FormatError("invalid compressed record length")
    return result


def read_limited(path, limit):
    path = Path(path)
    if not path.is_file() or path.stat().st_size > limit:
        raise ValueError(f"expected a regular file up to {limit:,} bytes: {path}")
    return path.read_bytes()
