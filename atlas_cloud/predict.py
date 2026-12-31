"""Inference with no chart labels. Optional CSV contains one numeric point per row."""
import argparse
import csv
from pathlib import Path
import numpy as np
import torch
if __package__:
    from .cae import ChartAE
    from .surfaces import mesh
else:
    from cae import ChartAE
    from surfaces import mesh


@torch.no_grad()
def predict(path, inputs=None, out=None, device="cpu"):
    model, meta = ChartAE.load(path, device)
    dim = model.bank.center.shape[2]
    if inputs is None:
        if meta.get("space") == "cloud":
            raise ValueError("pass --input points.csv in the original coordinate system")
        s = mesh(meta["space"], meta["seed"])
        x = s.sample("test", 64, device).x.flatten(0, 1)
    else:
        a = np.loadtxt(inputs, delimiter=",", ndmin=2)
        if a.shape[1] != dim or not len(a) or not np.isfinite(a).all():
            raise ValueError(f"expected a finite, headerless N x {dim} CSV")
        x = torch.tensor(a, dtype=torch.float32, device=device)
    outputs = []
    center = x.new_tensor(meta.get("center", 0.))
    scale = float(meta.get("scale", 1.))
    for batch in x.split(1024):
        ids, z = model.encode((batch-center)/scale)
        y = model.decode(ids, z)*scale+center
        err = (batch-y).square().mean(1)
        outputs.append(torch.cat([ids[:, None], z, y, err[:, None]], 1).cpu())
    matrix = torch.cat(outputs)
    print("space", meta["space"], "charts", len(model.groups), "n", len(x),
          "routed MSE", matrix[:, -1].mean().item())
    if out is not None:
        header = ["chart"] + [f"z{i}" for i in range(z.shape[1])]
        header += [f"reconstructed{i}" for i in range(dim)] + ["mse"]
        with Path(out).open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            for row in matrix.tolist():
                w.writerow([int(row[0]), *row[1:]])
    return matrix


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--input", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    a = p.parse_args()
    torch.set_num_threads(1)
    predict(a.model, a.input, a.out, a.device)

