"""Aggregate search runs, checking budget and event accounting. Uses stdlib."""
import argparse
import csv
from pathlib import Path
from statistics import mean, stdev
from collections import defaultdict


def read(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def summarize(root):
    by_mode = defaultdict(list)
    actions = defaultdict(list)
    paths = [root/"metrics.csv"] if (root/"metrics.csv").exists() else sorted(root.glob("*/metrics.csv"))
    if not paths:
        raise FileNotFoundError("no metrics.csv below "+str(root))
    for path in paths:
        for r in read(path):
            if r["source"] != "infeasible":
                for phase in ("val","test"):
                    risk = max(float(r[phase+"_"+key])/float(r["limit_"+key])
                               for key in ("local","routed","tail"))
                    if (risk <= 1) != bool(int(r[phase+"_ok"])):
                        raise ValueError("budget flag mismatch")
                if r["mode"] == "adaptive" and r["val_ok"] != "1":
                    raise ValueError("adaptive result outside validation budget")
            by_mode[r["space"],r["factor"],r["mode"]].append(r)
        for r in read(path.with_name("events.csv")):
            if r["status"] == "applied" and r["move"] == "merge" and float(r["risk"]) > 1:
                raise ValueError("over-budget merge")
            actions[r["space"],r["factor"]].append(r)
    rows = []
    for key, records in sorted(by_mode.items()):
        space, factor, mode = key
        if len(set(r["seed"] for r in records)) != len(records):
            raise ValueError("duplicate metric for a seed")
        valid = [r for r in records if r["source"] != "infeasible"]
        row = dict(space=space, factor=factor, mode=mode, trials=len(records),
                   returned=len(valid), val_ok=sum(int(r["val_ok"]) for r in valid),
                   test_ok=sum(int(r["test_ok"]) for r in valid),
                   ordinary_ok=sum(int(r["ordinary_ok"]) for r in valid))
        for field in ("k","params","edges","test_local","test_routed","test_tail","test_hit"):
            data = [float(r[field]) for r in valid]
            row[field] = mean(data) if data else ""
            if field in ("k", "test_routed"):
                row[field+"_sd"] = stdev(data) if len(data) > 1 else ""
        if mode == "adaptive":
            es = actions[space, factor]
            links = {r["seed"]: int(r["k"]) for r in by_mode[space, factor, "link"]}
            row["saved_k_trials"] = sum(int(r["k"]) < links[r["seed"]] for r in valid)
            row["saved_and_test_ok"] = sum(int(r["k"]) < links[r["seed"]] and
                                            r["test_ok"]=="1" for r in valid)
            row["reference_fallback"] = sum(r["source"]=="reference" for r in valid)
            row["attempts_over_budget"] = sum(r["status"]=="over_budget" for r in es)
            row["topology_blocked"] = sum(int(r["topology_blocked"]) for r in es)
            winners = {r["seed"]:r["source"] for r in valid}
            for action in ("split", "merge"):
                applied = [r for r in es if r["status"]=="applied" and r["move"]==action]
                row[action+"s"] = len(applied)
                row["selected_"+action+"s"] = sum(winners.get(r["seed"])==r["start"]
                                                  for r in applied)
        rows.append(row)
        print(space, factor, mode, 'K', row["k"], 'test', row["test_ok"], '/', row["trials"])
    with (root/"summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path("results"))
    summarize(parser.parse_args().root)

