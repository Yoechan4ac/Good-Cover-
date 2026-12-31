"""Disjoint synthetic feature tensors for a reproducible end-to-end example."""

from pathlib import Path

import numpy as np


def features(seed, shape, dim=128, noise=0.003):
    # Reuse only the data-generating map. Vectors and noise are independent.
    basis = np.random.default_rng(710).normal(size=(7, dim))
    rng = np.random.default_rng(seed)
    a, b = rng.uniform(-np.pi, np.pi, (2, *shape))
    signals = np.stack(
        [
            np.sin(a),
            np.cos(a),
            np.sin(b),
            np.cos(b),
            0.4 * np.sin(a + b),
            0.3 * np.cos(a - b),
            0.2 * np.sin(a * 2),
        ],
        axis=-1,
    )
    x = signals @ basis / 1.5
    return (x + noise * rng.normal(size=x.shape)).astype(np.float32)


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("demo_run"))
    folder = parser.parse_args().out
    folder.mkdir(parents=True, exist_ok=True)
    for name, seed, shape in [("train", 20, (3072,)), ("features", 21, (32, 64))]:
        with (folder / f"{name}.npy").open("xb") as f:
            np.save(f, features(seed, shape), allow_pickle=False)


if __name__ == "__main__":
    main()
