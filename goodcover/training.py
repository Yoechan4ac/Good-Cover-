"""Train on the empirical cover. Only validation codes enter layout selection."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from .arrays import check_columns, features
from .codec import compress, decompress
from .metrics import encode_checked
from .model import MAX_FEATURES, MAX_MODEL_BYTES, Decoder, Model


def _basis(z, rank, seed):
    """Thin local PCA. Use a bounded randomized range for wide, low-rank inputs."""
    n, d = z.shape
    r = min(rank, d, n - 1)
    result = np.zeros((rank, d), dtype=np.float32)
    if r <= 0:
        return result
    if min(n, d) > max(128, 2 * r):
        rng = np.random.default_rng(seed)
        probe = rng.normal(size=(d, r + 12))
        q = np.linalg.qr(z @ probe, mode="reduced")[0]
        for _ in range(2):
            q = np.linalg.qr(z @ (z.T @ q), mode="reduced")[0]
        z = q.T @ z
    if z.shape[0] >= d:
        basis = np.linalg.eigh(z.T @ z)[1][:, ::-1].T
    else:
        basis = np.linalg.svd(z, full_matrices=False)[2]
    result[:r] = basis[:r]
    return result


def _rank_hint(z, seed):
    """Global PCA rank for 99% training variance, capped at 64 for automatic search."""
    n, d = z.shape
    cap = min(n - 1, d, 64)
    basis = _basis(z, cap, seed)
    projection = z @ basis.T
    energy = np.sum(projection**2, axis=0).cumsum() / np.sum(z**2)
    return min(cap, 1 + int(np.searchsorted(energy, 0.99))), projection


def _linear(cover, val, center, scale, latent, bits, seed, target, rank_hint, projection):
    from atlas_cloud.cloud import CloudMesh, CloudSample
    from atlas_cloud.topology import Topology

    z = cover.points
    n, d = z.shape
    # For wide features, rank potential contractions on a small training-only
    # projection. The nerve, chart support, encoders and validation use all features.
    score_x = z if d <= 64 else projection
    mesh = CloudMesh(z[cover.landmarks], cover.faces, min(cover.latent, score_x.shape[1]), seed)
    sample = CloudSample(score_x[:, None, :], None, cover.active, None)
    top = Topology(mesh, sample)
    path = top.path("forest")
    sizes = [top.n]
    while sizes[-1] > min(path):
        sizes.append(max(min(path), sizes[-1] // 2))
    cap = min(d, n - 1, 64)
    if latent is not None:
        ranks = [latent]
    else:
        ranks = sorted(
            {min(cap, i) for i in (1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 64, cover.latent, rank_hint)}
        )
    ref = (val - center) / scale
    denom = np.linalg.norm(ref)
    if denom == 0:
        raise ValueError("validation set has no variation around the training mean")
    cache = {}
    records = []
    for k in sizes:
        layout = path[k]
        top.audit(layout)
        if k * d * (max(ranks) + 1) * 2 > MAX_MODEL_BYTES:
            continue
        for group in layout.groups:
            if group not in cache:
                patch = z[top.facets(group)]
                offset = patch.mean(0)
                basis = _basis(patch - offset, max(ranks), seed + group[0])
                # Use the exact stored basis during validation and encoding.
                cache[group] = (offset.astype(np.float32), basis.astype(np.float16))
        offsets = np.stack([cache[g][0] for g in layout.groups])
        for rank in ranks:
            basis = np.stack([cache[g][1][:rank] for g in layout.groups]).astype(np.float32)
            model = Model(Decoder(center, scale, offsets, (basis,)))
            data = compress(val, model, bits=bits)
            pred = decompress(data, max_bytes=val.nbytes)
            error = float(np.linalg.norm((val.astype(np.float64) - pred) / scale) / denom)
            records.append(dict(charts=k, latent=rank, validation_error=error, bytes=len(data)))
            # No larger rank is required to meet this validation target for this layout.
            if error <= target:
                break
    if not records:
        raise ValueError("model too large, reduce initial chart count or latent dimension")
    allowed = max(target, min(r["validation_error"] for r in records) * 1.10)
    eligible = [r for r in records if r["validation_error"] <= allowed]
    if any(r["validation_error"] <= target for r in eligible):
        eligible = [r for r in eligible if r["validation_error"] <= target]
    chosen = min(eligible, key=lambda r: (r["bytes"], r["validation_error"]))
    layout = path[chosen["charts"]]
    rank = chosen["latent"]
    offsets = np.stack([cache[g][0] for g in layout.groups])
    basis = np.stack([cache[g][1][:rank] for g in layout.groups]).astype(np.float32)
    model = Model(Decoder(center, scale, offsets, (basis,)))
    return model, dict(
        validation_target=target,
        target_met=chosen["validation_error"] <= target,
        selection=chosen,
        candidates=records,
        groups=layout.groups,
        score_dimensions=score_x.shape[1],
        final_betti=top.audit(layout),
    )


def _cae(cover, val, test, center, scale, seed, steps, gate_steps, hidden, projection):
    import torch

    from atlas_cloud.cloud import train_cloud

    if min(steps, gate_steps, hidden) < 1:
        raise ValueError("steps, gate_steps and hidden must be positive")
    with TemporaryDirectory() as folder, torch.random.fork_rng(devices=[]):
        settings = SimpleNamespace(
            device="cpu",
            seed=seed,
            steps=steps,
            gate_steps=gate_steps,
            hidden=hidden,
            budget=None,
            factor=1.10,
            tail_factor=1.25,
            out=Path(folder),
            width=4,
        )
        previous = torch.get_num_threads()
        try:
            detail = train_cloud(
                cover, val, test, settings, verbose=False, score_features=projection
            )
        finally:
            torch.set_num_threads(previous)
        if "final_charts" not in detail:
            raise ValueError("no feasible CAE layout met the validation budget")
        model = Model.load(settings.out / "cloud.pt")
    return replace(model, decoder=replace(model.decoder, center=center, scale=scale)), detail


def fit(
    values,
    *,
    method="linear",
    latent=None,
    charts=None,
    neighbors=None,
    standardize=False,
    bits=10,
    target=0.10,
    seed=100,
    sample_limit=8192,
    columns=None,
    steps=480,
    gate_steps=700,
    hidden=None,
):
    """Fit a portable model, returning it alongside a validation and held-out report.

    The split is by unique vector, not by row. Use separate inputs for independent
    entities, sessions or future time periods. The limit applies only during fitting.
    """
    from atlas_cloud.cloud import split_rows
    from atlas_cloud.cover import fit_cover

    values = features(values)
    d = values.shape[-1]
    if d > MAX_FEATURES:
        raise ValueError(f"at most {MAX_FEATURES} features are supported")
    columns = check_columns(columns, d)
    if method not in ("linear", "cae"):
        raise ValueError("method must be linear or cae")
    if not (0 < target < np.inf) or type(bits) is not int or not 2 <= bits <= 16:
        raise ValueError("expected positive target and 2 to 16 bits")
    if not 0 <= seed < 2**32 or sample_limit < 12:
        raise ValueError("use a nonnegative 32-bit seed and sample_limit >= 12")
    vectors = values.reshape(-1, d)
    if len(vectors) > sample_limit:
        idx = np.random.default_rng(seed).choice(len(vectors), sample_limit, replace=False)
        vectors = vectors[idx]
    unique = np.unique(vectors, axis=0)
    if len(unique) < 12:
        raise ValueError("training requires at least 12 distinct vectors in the sample")
    codes = split_rows(unique, seed)
    train, val, test = (unique[codes == i] for i in range(3))
    if latent is not None and not 1 <= latent <= min(d, len(train) - 1):
        raise ValueError("latent must be between one and min(features, training vectors - 1)")
    x = train.astype(np.float64)
    offset = x.mean(0) if standardize else np.zeros(d)
    spread = x.std(0) if standardize else np.ones(d)
    spread[spread == 0] = 1.0
    cover = fit_cover((x - offset) / spread, charts=charts, neighbors=neighbors, dim=latent)
    center, scale = offset + cover.center * spread, spread * cover.scale
    rank_hint, projection = _rank_hint(cover.points, seed)
    if method == "linear":
        model, detail = _linear(
            cover, val, center, scale, latent, bits, seed, target, rank_hint, projection
        )
    else:
        # The local dimension in the research estimator can underfit highly curved
        # features after merging charts. Estimate a code width from training data only.
        if latent is None:
            code_dim = min(max(1, d - 1), 16, max(cover.latent, rank_hint))
            cover = replace(cover, report={**cover.report, "latent": code_dim})
        width = max(16, 2 * cover.latent) if hidden is None else hidden
        model, detail = _cae(
            cover,
            (val - offset) / spread,
            (test - offset) / spread,
            center,
            scale,
            seed,
            steps,
            gate_steps,
            width,
            projection if d > 64 and cover.latent < projection.shape[1] else None,
        )
    model = replace(model, columns=columns)
    # Validate the serialized model. The held-out codec measurements cannot change it.
    model = Model.from_bytes(model.to_bytes())
    _, scores = encode_checked(test, model, bits=bits, columns=columns)
    report = dict(
        method=method,
        seed=seed,
        bits=bits,
        standardize=standardize,
        input_shape=values.shape,
        sampled_rows=len(vectors),
        distinct=len(unique),
        train_rows=len(train),
        validation_rows=len(val),
        test_rows=len(test),
        features=d,
        latent=model.decoder.latent,
        training_rank_hint=rank_hint,
        charts=model.decoder.charts,
        model_bytes=len(model.to_bytes()),
        decoder_bytes=scores["decoder_bytes"],
        initial_charts=cover.report["charts"],
        betti=cover.report["betti"],
        topology_certified=False,
        warnings=list(cover.report["warnings"]),
        training=detail,
        test=scores,
    )
    if len(vectors) < values.size // d:
        report["warnings"].append("Training used a seeded subsample. Compression keeps all rows.")
    if method == "linear" and not detail["target_met"]:
        report["warnings"].append(
            "Validation target missed. Inspect errors before using this model."
        )
    if method == "cae" and not detail["test_ok"]:
        report["warnings"].append("The original CAE test budget was exceeded.")
    if scores["compression_ratio"] < 1:
        report["warnings"].append("Held-out archive exceeds raw array size including the decoder.")
    return model, report
