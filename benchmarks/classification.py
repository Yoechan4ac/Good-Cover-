"""Measure how storing penultimate-layer features changes a frozen digit classifier.

Run python -m benchmarks.classification --out demo_run/classification.csv.
All learning, including learning the feature map, uses only the gallery.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .evaluate import digits_split, measure


def feature_task(seed, digits=None):
    x, test, y, labels = digits_split(seed, digits, labels=True)
    # Fixed architecture, optimizer and number of updates. No early stopping on the query set.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        features = nn.Sequential(nn.Linear(64, 128), nn.Tanh())
        head = nn.Linear(128, 10)
        network = nn.Sequential(features, head)
        optimizer = torch.optim.Adam(network.parameters(), lr=0.01)
        train = torch.from_numpy(x / 16.0)
        targets = torch.from_numpy(y.astype(np.int64))
        for _ in range(150):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(network(train), targets)
            loss.backward()
            optimizer.step()

    network.eval()
    with torch.no_grad():
        pool = features(train).numpy()
        query = features(torch.from_numpy(test / 16.0)).numpy()

    @torch.no_grad()
    def predict(data):
        return head(torch.from_numpy(data.astype(np.float32, copy=False))).argmax(1).numpy()

    original = predict(query)

    def task_metrics(restored):
        prediction = predict(restored)
        return dict(
            original_accuracy=float(np.mean(original == labels)),
            restored_accuracy=float(np.mean(prediction == labels)),
            prediction_agreement=float(np.mean(original == prediction)),
            predictions_changed=int(np.count_nonzero(original != prediction)),
        )

    return pool, query, task_metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[110, 120, 130, 140, 150])
    p.add_argument("--digits", type=Path, help="optional local npz with x and y from load_digits()")
    args = p.parse_args()
    torch.set_num_threads(1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    methods = ("global-pca", "linear", "cae")
    with args.out.open("x", encoding="utf-8", newline="") as f:
        writer = None
        for seed in args.seeds:
            task = feature_task(seed, args.digits)
            for row in measure("digits-hidden128", seed, methods, *task):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                print(
                    seed,
                    row["method"],
                    f"{row['ratio']:.2f}x",
                    f"accuracy {row['restored_accuracy']:.2%}",
                    f"changed {row['predictions_changed']} of {row['rows']}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
