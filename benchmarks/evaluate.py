"""Run from the repository root with python -m benchmarks.evaluate.

No network access is needed. Digits ships with scikit-learn. All archive sizes
include the data-dependent parameters needed by the receiver.
"""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from examples.make_features import features
from goodcover import Model, compress, decompress, fit, inspect, quality
from goodcover.model import Decoder


def digits_split(seed, digits=None, *, labels=False):
    """Keep duplicate feature rows out of the query set, including in the task evaluation."""
    if digits:
        with np.load(digits, allow_pickle=False) as f:
            x = f["x"].astype("f4")
            if labels:
                y = f["y"]
    else:
        from sklearn.datasets import load_digits

        dataset = load_digits()
        x, y = dataset.data.astype("f4"), dataset.target
    x, keep = np.unique(x, axis=0, return_index=True)
    order = np.random.default_rng(seed).permutation(len(x))
    split = round(0.70 * len(x))
    pool, query = order[:split], order[split:]
    if labels:
        return x[pool], x[query], y[keep[pool]], y[keep[query]]
    return x[pool], x[query]


def dataset(name, seed, digits=None):
    if name == "digits":
        return digits_split(seed, digits)
    if name == "features128":
        return features(seed, (3072,)), features(seed + 1, (32, 64))
    if name == "noise128":
        rng = np.random.default_rng(seed)
        return rng.normal(size=(3072, 128)).astype("f4"), rng.normal(size=(32, 64, 128)).astype(
            "f4"
        )
    raise ValueError(name)


def _norm(x):
    x = x.reshape(-1, x.shape[-1]).astype(np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-30)


def top10(reference, x):
    scores = _norm(x) @ reference.T
    return np.argpartition(scores, -10, axis=1)[:, -10:]


def traditional(test):
    f = io.BytesIO()
    np.savez_compressed(f, data=test)
    with np.load(io.BytesIO(f.getvalue()), allow_pickle=False) as saved:
        yield "npz-lossless", len(f.getvalue()), saved["data"]
    f = io.BytesIO()
    np.save(f, test.astype("f2"), allow_pickle=False)
    yield "float16-npy", len(f.getvalue()), np.load(io.BytesIO(f.getvalue())).astype("f4")
    # Per-feature ranges are side information. Include them in the stored byte count.
    rows = test.reshape(-1, test.shape[-1])
    low = rows.min(0)
    step = np.ptp(rows, axis=0) / 255
    q = np.rint((test - low) / np.where(step > 0, step, 1)).clip(0, 255).astype("u1")
    f = io.BytesIO()
    np.savez_compressed(f, q=q, low=low, step=step)
    with np.load(io.BytesIO(f.getvalue()), allow_pickle=False) as saved:
        y = saved["q"] * saved["step"] + saved["low"]
    yield "scalar8-npz", len(f.getvalue()), y
    # Direct scalar baseline for the same max absolute error as the bounded modes.
    # The headroom covers float32 rounding for all three benchmark generators.
    step = 0.01999
    signed = np.rint(test.astype(np.float64) / step).astype(np.int32)
    if np.abs(signed).max() > 32767:
        raise ValueError("direct quantizer exceeded the range of this benchmark")
    f = io.BytesIO()
    np.savez_compressed(f, q=signed.astype("i2"), step=step)
    with np.load(io.BytesIO(f.getvalue()), allow_pickle=False) as saved:
        y = (saved["q"] * saved["step"]).astype("f4")
    if np.abs(test.astype(float) - y).max() > 0.01:
        raise AssertionError("direct scalar baseline failed the requested error bound")
    yield "scalar-bounded", len(f.getvalue()), y


def single_pca(pool):
    # Same deduplication and train split as the chart models. No validation or test rows.
    from atlas_cloud.cloud import split_rows

    x = np.unique(pool, axis=0)
    train = x[split_rows(x, 100) == 0].astype(float)
    center = train.mean(0)
    _, s, v = np.linalg.svd(train - center, full_matrices=False)
    rank = int(np.searchsorted(np.cumsum(s * s), 0.99 * (s * s).sum())) + 1
    d = train.shape[1]
    basis = v[None, :rank].astype(np.float16).astype(np.float32)
    return Model(Decoder(center, np.ones(d), np.zeros((1, d), "f4"), (basis,)))


def measure(name, seed, methods, pool, test, task_metrics=None):
    # The retrieval index uses original gallery vectors. No query is also a gallery vector.
    ref = _norm(pool)
    target = top10(ref, test)

    def row(method, size, pred, charts="", latent="", decoder="", bound="", test_ok=""):
        found = top10(ref, pred)
        recall = np.mean((found[:, :, None] == target[:, None, :]).any(2))
        return dict(
            dataset=name,
            seed=seed,
            method=method,
            rows=len(target),
            features=test.shape[-1],
            charts=charts,
            latent=latent,
            max_error_limit=bound,
            raw_bytes=test.nbytes,
            stored_bytes=size,
            decoder_bytes=decoder,
            ratio=test.nbytes / size,
            **quality(test, pred),
            recall_at_10=float(recall),
            cae_budget_passed=test_ok,
            **(task_metrics(pred) if task_metrics is not None else {}),
        )

    for tag, size, decoded in traditional(test):
        yield row(tag, size, decoded, bound=0.01 if tag == "scalar-bounded" else "")
    for method in methods:
        passed = ""
        if method == "global-pca":
            model = single_pca(pool)
        else:
            model, report = fit(pool, method=method)
            if method == "cae":
                passed = int(report["training"]["test_ok"])
        cases = [(method, "auto", None)]
        if method == "cae":
            cases.append(("cae-gate", "gate", None))
        if method != "global-pca":
            cases.append((method + "-bounded", "auto", 0.01))
        for tag, route, tolerance in cases:
            blob = compress(test, model, route=route, max_error=tolerance)
            y = decompress(blob)
            if tolerance and np.abs(test.astype(float) - y).max() > tolerance:
                raise AssertionError("requested error limit exceeded")
            d = model.decoder
            yield row(
                tag,
                len(blob),
                y,
                d.charts,
                d.latent,
                inspect(blob).decoder_bytes,
                tolerance or "",
                passed,
            )


def trial(name, seed, methods, digits):
    return measure(name, seed, methods, *dataset(name, seed, digits))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["digits", "features128", "noise128"],
        default=["digits", "features128", "noise128"],
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=["global-pca", "linear", "cae"],
        default=["global-pca", "linear", "cae"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[110, 120, 130, 140, 150])
    parser.add_argument("--digits", type=Path, help="optional local npz with x from load_digits()")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="") as f:
        writer = None
        for dataset_name in args.datasets:
            for seed in args.seeds:
                for record in trial(dataset_name, seed, args.methods, args.digits):
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(record), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(record)
                    f.flush()
                    print(
                        dataset_name,
                        seed,
                        record["method"],
                        f"{record['ratio']:.2f}x",
                        f"RMSE {record['rmse']:.5g}",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
