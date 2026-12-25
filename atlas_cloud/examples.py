"""Synthetic data generator, separate from cover fitting. No triangulation."""
import argparse
from pathlib import Path
import numpy as np


def points(name, n, seed=0, noise=0.):
    rng = np.random.default_rng(seed)
    a, b = rng.uniform(-np.pi, np.pi, (2,n))
    if name == "circle":
        x = np.stack([np.cos(a), np.sin(a)], axis=1)
    elif name == "sphere":
        x = rng.normal(size=(n, 3))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
    elif name == "torus":
        x = np.stack([(2+np.cos(b))*np.cos(a), (2+np.cos(b))*np.sin(a), np.sin(b)], axis=1)
    elif name == "flat":
        x = np.stack([np.cos(a), np.sin(a), np.cos(b), np.sin(b)], axis=1)
    elif name == "disk":
        x = np.stack([np.cos(a), np.sin(a)], axis=1)*np.sqrt(rng.random((n,1)))
    else:
        raise ValueError(name)
    return x + noise*rng.normal(size=x.shape)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--shape", choices=["circle","sphere","torus","flat","disk"], default="torus")
    cli.add_argument("--n", type=int, default=3000)
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--noise", type=float, default=0.)
    cli.add_argument("--out", type=Path, default=Path("points.csv"))
    args = cli.parse_args()
    np.savetxt(args.out, points(args.shape,args.n,args.seed,args.noise), delimiter=",", fmt="%.12g")

