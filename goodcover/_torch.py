"""One-way import of the original repository's ChartAE checkpoints."""

from __future__ import annotations

import pickle

import numpy as np

from ._binary import FormatError
from .model import MAX_MODEL_BYTES, Decoder, Model


def load_checkpoint(path):
    try:
        import torch
    except ImportError as exc:
        raise ValueError("opening .pt requires PyTorch, or export to .gcm first") from exc
    if path.stat().st_size > MAX_MODEL_BYTES:
        raise FormatError("checkpoint exceeds 256 MiB")
    try:
        bundle = torch.load(path, map_location="cpu", weights_only=True)
        state, spec, meta = bundle["state"], bundle["spec"], bundle["meta"]

        def array(name):
            return state[name].detach().to(torch.float32).numpy().copy()

        def layer(i):
            return array(f"bank.w.{i}"), array(f"bank.b.{i}").squeeze(1)

        d = int(spec["dim"])
        center = np.asarray(meta.get("center", np.zeros(d)), dtype=np.float64)
        scale = np.broadcast_to(np.asarray(meta.get("scale", 1.0), dtype=np.float64), (d,)).copy()
        dec = Decoder(center, scale, array("bank.center").squeeze(1), layer(2) + layer(3))
        gate = tuple(array(f"gate.{i}.{part}") for i in (0, 2, 4) for part in ("weight", "bias"))
        assignment = array("assignment")
        if (
            not np.isin(assignment, (0, 1)).all()
            or not (assignment.sum(1) == 1).all()
            or assignment.shape[1] != dec.charts
            or spec["latent"] != dec.latent
            or spec["hidden"] != dec.hidden
        ):
            raise FormatError("invalid chart dimensions or assignment")
        groups = [tuple(np.flatnonzero(row)) for row in assignment.T]
        if groups != list(map(tuple, spec["groups"])):
            raise FormatError("assignment and chart groups disagree")
        return Model(dec, layer(0) + layer(1), gate, assignment.argmax(1))
    except (
        AttributeError,
        TypeError,
        KeyError,
        ValueError,
        IndexError,
        RuntimeError,
        EOFError,
        pickle.UnpicklingError,
    ) as exc:
        raise FormatError(f"invalid or unsupported ChartAE checkpoint: {exc}") from exc
