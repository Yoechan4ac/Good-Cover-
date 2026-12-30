"""Validate a complete evaluation table and summarize the repeated file measurements."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev

TASK_SCORES = ("original_accuracy", "restored_accuracy", "prediction_agreement")


def summarize(rows):
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        key = row["dataset"], row["method"], row["seed"]
        if key in seen:
            raise ValueError(f"duplicate trial {key}")
        seen.add(key)
        numerical = ("ratio", "rmse", "max_abs", "relative_l2", "mean_cosine", "recall_at_10")
        if not all(math.isfinite(float(row[k])) for k in numerical):
            raise ValueError(f"nonfinite metric {key}")
        expected = int(row["raw_bytes"]) / int(row["stored_bytes"])
        if not math.isclose(float(row["ratio"]), expected):
            raise ValueError(f"size mismatch {key}")
        if row["max_error_limit"] and float(row["max_abs"]) > float(row["max_error_limit"]):
            raise ValueError(f"exceeded absolute error limit {key}")
        if not 0 <= float(row["recall_at_10"]) <= 1 or not -1 <= float(row["mean_cosine"]) <= 1:
            raise ValueError(f"invalid similarity or retrieval score {key}")
        if "original_accuracy" in row and not all(0 <= float(row[k]) <= 1 for k in TASK_SCORES):
            raise ValueError(f"invalid classification score {key}")
        groups[key[:2]].append(row)
    if not groups:
        raise ValueError("no measurements")
    seeds = {row["seed"] for row in rows}
    for (dataset, method), items in groups.items():
        if {row["seed"] for row in items} != seeds:
            raise ValueError(f"missing a trial for {dataset} {method}")
        aggregate = dict(dataset=dataset, method=method, runs=len(items))
        metrics = ("ratio", "rmse", "relative_l2", "mean_cosine", "recall_at_10")
        if "original_accuracy" in items[0]:
            metrics += TASK_SCORES
        for name in metrics:
            vals = [float(item[name]) for item in items]
            aggregate[f"{name}_mean"] = fmean(vals)
            aggregate[f"{name}_sd"] = stdev(vals) if len(vals) > 1 else ""
        aggregate["worst_max_abs"] = max(float(item["max_abs"]) for item in items)
        aggregate["cae_budget_pass_count"] = (
            sum(int(item["cae_budget_passed"]) for item in items)
            if items[0]["cae_budget_passed"]
            else ""
        )
        yield aggregate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    with args.input.open(encoding="utf-8", newline="") as f:
        summaries = list(summarize(list(csv.DictReader(f))))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summaries)


if __name__ == "__main__":
    main()
