"""Portable chart models. Only importing original .pt files requires PyTorch."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from ._binary import FormatError, Reader, read_limited, seal, unseal
from .arrays import check_columns

MAX_MODEL_BYTES = 256 * 1024**2
MAX_FEATURES = 65535
MAX_CHARTS = 4096


def _check(values, shape, name):
    if values.shape != shape or not np.isfinite(values).all():
        raise FormatError(f"invalid {name}, expected finite values of shape {shape}")


def _floats(arrays):
    return b"".join(np.asarray(a, dtype="<f4").tobytes() for a in arrays)


@dataclass(frozen=True)
class Decoder:
    """All the weights needed at the receiver, in original chart order."""

    center: np.ndarray  # global normalization, always in float64
    scale: np.ndarray
    offsets: np.ndarray  # training centroid per chart
    weights: tuple  # linear basis or (W2, b2, W3, b3)

    @property
    def charts(self):
        return self.offsets.shape[0]

    @property
    def dim(self):
        return len(self.center)

    @property
    def latent(self):
        return self.weights[0].shape[1]

    @property
    def hidden(self):
        return 0 if len(self.weights) == 1 else self.weights[0].shape[2]

    @property
    def kind(self):
        return "cae" if self.hidden else "linear"

    def __post_init__(self):
        d, l, k, h = self.dim, self.latent, self.charts, self.hidden
        if not (1 <= l <= d <= MAX_FEATURES and 1 <= k <= MAX_CHARTS and 0 <= h <= 65535):
            raise FormatError("unsupported decoder dimensions")
        _check(self.center, (d,), "center")
        _check(self.scale, (d,), "scale")
        if (self.scale <= 0).any():
            raise FormatError("expected positive scale")
        _check(self.offsets, (k, d), "chart offsets")
        shapes = [(k, l, h), (k, h), (k, h, d), (k, d)] if h else [(k, l, d)]
        if len(self.weights) != len(shapes):
            raise FormatError("wrong number of decoder weights")
        for w, shape in zip(self.weights, shapes, strict=True):
            _check(w, shape, "decoder weights")

    def to_bytes(self, *, compact=False):
        half = compact and self.hidden and all(np.max(np.abs(w)) <= 65504 for w in self.weights)
        magic = b"GCH1" if half else b"GCD1"
        header = struct.pack("<4s4H", magic, self.dim, self.latent, self.charts, self.hidden)
        norm = np.stack([self.center, self.scale]).astype("<f8").tobytes()
        # Orthonormal basis entries are in [-1, 1]. Store them at half precision.
        if half or not self.hidden:
            layers = b"".join(w.astype("<f2").tobytes() for w in self.weights)
        else:
            layers = _floats(self.weights)
        return header + norm + _floats((self.offsets,)) + layers

    @classmethod
    def read(cls, r):
        magic, d, l, k, h = r.unpack("<4s4H")
        if magic not in (b"GCD1", b"GCH1") or (not h and magic == b"GCH1"):
            raise FormatError("unknown decoder version")
        center, scale = r.array("<f8", 2, d)
        offsets = r.array("<f4", k, d)
        if h:
            dtype = "<f2" if magic == b"GCH1" else "<f4"
            shapes = [(k, l, h), (k, h), (k, h, d), (k, d)]
            weights = tuple(r.array(dtype, *s).astype(np.float32, copy=False) for s in shapes)
        else:
            weights = (r.array("<f2", k, l, d).astype(np.float32),)
        return cls(center, scale, offsets, weights)

    @property
    def identity(self):
        return sha256(self.to_bytes()).digest()

    def local(self, i, z):
        if self.hidden:
            w, b, v, c = self.weights
            y = np.tanh(z @ w[i] + b[i]) @ v[i] + c[i]
        else:
            y = z @ self.weights[0][i]
        return y + self.offsets[i]

    def decode(self, ids, z):
        ids = np.asarray(ids)
        z = np.asarray(z, dtype=np.float64)
        if (
            ids.ndim != 1
            or ids.dtype.kind not in "iu"
            or (ids < 0).any()
            or (ids >= self.charts).any()
        ):
            raise FormatError("invalid chart index")
        _check(z, (len(ids), self.latent), "latent vectors")
        result = np.empty((len(ids), self.dim), dtype=np.float64)
        for i in np.unique(ids):
            pos = np.flatnonzero(ids == i)
            result[pos] = self.local(i, z[pos])
        return result * self.scale + self.center


@dataclass(frozen=True)
class Model:
    """A fitted local linear atlas or an exported ChartAE with its original gate."""

    decoder: Decoder
    encoder: tuple = ()
    gate: tuple = ()
    assignment: np.ndarray | None = None
    columns: tuple | None = None

    def __post_init__(self):
        d, l, k, h = self.decoder.dim, self.decoder.latent, self.decoder.charts, self.decoder.hidden
        check_columns(self.columns, d)
        if not h:
            if self.encoder or self.gate or self.assignment is not None:
                raise FormatError("linear charts use tied weights")
            return
        if self.assignment is None or self.assignment.ndim != 1:
            raise FormatError("missing chart assignment")
        n = len(self.assignment)
        if (
            not k <= n <= 65535
            or self.assignment.dtype.kind not in "iu"
            or not np.array_equal(np.unique(self.assignment), np.arange(k))
        ):
            raise FormatError("invalid chart partition")
        shapes = [
            (k, d, h),
            (k, h),
            (k, h, l),
            (k, l),
            (64, d),
            (64,),
            (64, 64),
            (64,),
            (n, 64),
            (n,),
        ]
        if len(self.encoder) != 4 or len(self.gate) != 6:
            raise FormatError("missing encoder or gate weights")
        for w, shape in zip(self.encoder + self.gate, shapes, strict=True):
            _check(w, shape, "encoder weights")

    def to_bytes(self):
        result = b"GCM1" + self.decoder.to_bytes()
        if self.decoder.hidden:
            result += struct.pack("<H", len(self.assignment))
            result += self.assignment.astype("<u2").tobytes() + _floats(self.encoder + self.gate)
        labels = (
            json.dumps(self.columns, ensure_ascii=False).encode("utf-8") if self.columns else b""
        )
        if len(labels) > 1024**2:
            raise ValueError("CSV header exceeds 1 MiB")
        result += struct.pack("<I", len(labels)) + labels
        if len(result) + 32 > MAX_MODEL_BYTES:
            raise ValueError("model exceeds 256 MiB, reduce chart count or rank")
        return seal(result)

    @classmethod
    def from_bytes(cls, data):
        if len(data) > MAX_MODEL_BYTES:
            raise FormatError("model exceeds 256 MiB")
        r = Reader(unseal(data, b"GCM1"))
        r.take(4)
        dec = Decoder.read(r)
        d, l, k, h = dec.dim, dec.latent, dec.charts, dec.hidden
        if h:
            (n,) = r.unpack("<H")
            assignment = r.array("<u2", n)
            enc = (
                r.array("<f4", k, d, h),
                r.array("<f4", k, h),
                r.array("<f4", k, h, l),
                r.array("<f4", k, l),
            )
            gate = (
                r.array("<f4", 64, d),
                r.array("<f4", 64),
                r.array("<f4", 64, 64),
                r.array("<f4", 64),
                r.array("<f4", n, 64),
                r.array("<f4", n),
            )
            args = (enc, gate, assignment)
        else:
            args = ()
        (size,) = r.unpack("<I")
        if size > 1024**2:
            raise FormatError("CSV header exceeds 1 MiB")
        try:
            labels = json.loads(r.take(size).tobytes()) if size else None
            model = cls(dec, *args, columns=check_columns(labels, d))
        except (ValueError, RecursionError) as exc:
            raise FormatError(f"invalid model: {exc}") from exc
        r.finish()
        return model

    @classmethod
    def load(cls, path):
        """Load a numeric .gcm, or convert a trusted repository ChartAE checkpoint."""
        path = Path(path)
        if path.suffix.lower() == ".pt":
            from ._torch import load_checkpoint

            return load_checkpoint(path)
        return cls.from_bytes(read_limited(path, MAX_MODEL_BYTES))

    def _gate_ids(self, x):
        w, b, v, c, u, a = self.gate
        x = x.astype(np.float32)
        scores = np.tanh(np.tanh(x @ w.T + b) @ v.T + c) @ u.T + a
        # The denominator of softmax is shared by all groups.
        probs = np.exp(scores - scores.max(axis=1, keepdims=True))
        mass = np.column_stack(
            [probs[:, self.assignment == i].sum(1) for i in range(self.decoder.charts)]
        )
        return mass.argmax(1)

    def _encode_one(self, i, x):
        x = x - self.decoder.offsets[i]
        if not self.encoder:
            return x @ self.decoder.weights[0][i].T
        w, b, v, c = self.encoder
        return np.tanh(x @ w[i] + b[i]) @ v[i] + c[i]

    def _refine(self, i, x, z, steps):
        """Damped Gauss-Newton on the decoder. Reject any step that increases error."""
        w, b, v, c = (a[i].astype(np.float64) for a in self.decoder.weights)
        target = x - self.decoder.offsets[i] - c
        eye = np.eye(self.decoder.latent)
        for _ in range(steps):
            t = np.tanh(z @ w + b)
            residual = target - t @ v
            jac = (w[None] * (1 - t * t)[:, None, :]) @ v
            gram = jac @ jac.transpose(0, 2, 1)
            rhs = jac @ residual[:, :, None]
            step = np.linalg.solve(gram + 1e-5 * eye, rhs)[:, :, 0]
            trial = z + step
            new = target - np.tanh(trial @ w + b) @ v
            better = (new * new).sum(1) < (residual * residual).sum(1)
            if not better.any():
                break
            z[better] = trial[better]
        return z

    def encode(self, vectors, *, route="auto"):
        """Return a chart ID and unquantized code per row, without changing weights."""
        d = self.decoder
        x = np.asarray(vectors, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != d.dim or not len(x) or not np.isfinite(x).all():
            raise ValueError(f"expected a finite, nonempty N x {d.dim} array")
        if route == "auto":
            route = "refine" if d.hidden and d.latent <= 16 else "best"
        if route not in ("best", "refine", "gate") or (not d.hidden and route != "best"):
            raise ValueError("linear models support auto/best, CAEs also support gate/refine")
        if route == "refine" and d.latent > 64:
            raise ValueError("refine requires latent dimension <= 64, use best instead")
        x = (x - d.center) / d.scale
        ids = np.empty(len(x), dtype=np.intp)
        z = np.empty((len(x), d.latent), dtype=np.float64)
        if route == "gate":
            ids = self._gate_ids(x)
            for i in np.unique(ids):
                pos = ids == i
                z[pos] = self._encode_one(i, x[pos])
            return ids, z
        loss = np.full(len(x), np.inf)
        for i in range(d.charts):
            candidate = self._encode_one(i, x)
            delta = d.local(i, candidate) - x
            err = np.einsum("ij,ij->i", delta, delta)
            take = err < loss
            ids[take], z[take], loss[take] = i, candidate[take], err[take]
        if not np.isfinite(loss).all():
            raise ValueError("invalid reconstruction, check input units or normalization")
        if route == "refine":
            batch = max(1, min(4096, 1_048_576 // (d.latent * max(d.dim, d.hidden, d.latent))))
            for i in np.unique(ids):
                rows = np.flatnonzero(ids == i)
                for start in range(0, len(rows), batch):
                    p = rows[start : start + batch]
                    z[p] = self._refine(i, x[p], z[p], steps=4)
        return ids, z
