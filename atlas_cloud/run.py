"""Adaptive chart AE training. Example: python run.py --spaces torus --seeds 1"""
import argparse
import csv
import json
from pathlib import Path
import platform
from dataclasses import asdict
import time
import numpy as np
import torch
if __package__:
    from .surfaces import TARGET, mesh
    from .control import Learner, Controller, Limits, measure
    from .nerve import ordinary, betti, count_cells
    from .cae import ChartAE
else:
    from surfaces import TARGET, mesh
    from control import Learner, Controller, Limits, measure
    from nerve import ordinary, betti, count_cells
    from cae import ChartAE


@torch.no_grad()
def evaluate_model(model, sample, top):
    x = sample.x.flatten(0, 1)
    active = np.stack([top.active(sample, g) for g in model.groups])
    ids = model.probabilities(x).argmax(1)
    errors = (model.bank(x.expand(len(active), -1, -1))-x).square().mean(-1)
    errors = errors.reshape(len(active), *sample.x.shape[:2])
    s = measure(errors.cpu().numpy(), active, ids.reshape(sample.x.shape[:2]).cpu().numpy())
    actual = (model(x)-x).square().mean().item()
    if not np.isclose(s.routed, actual, atol=1e-7, rtol=1e-5):
        raise RuntimeError("router and stored error disagree")
    return s


def choose(agent, reference, fine, coarse, limits, width, log, keys):
    results = {}
    for tag, start in (("fine", fine), ("coarse", coarse)):
        ctl = Controller(agent, limits, width)
        layout = ctl.adapt(start)
        log.extend([{**keys, "start": tag, **e} for e in ctl.events])
        if layout is not None:
            results[tag] = layout
    if limits.risk(agent.evaluate(reference)) <= 1:
        results["reference"] = reference
    if not results:
        return "infeasible", None
    tag = min(results, key=lambda k: (results[k].k, limits.risk(agent.evaluate(results[k]))))
    return tag, results[tag]


def run_one(args, name, seed, events, rows):
    start_time = time.perf_counter()
    surface = mesh(name, seed)
    train = surface.sample("train", args.train, args.device)
    val = surface.sample("val", args.val, args.device)
    agent = Learner(surface, train, val, args.steps, args.gate_steps, args.hidden)
    top = agent.top
    link = top.path("link")
    forest = top.path("forest")
    ref, small = link[min(link)], forest[min(forest)]
    fine = forest[min(top.n, ref.k+2)]
    coarse = forest[max(min(forest), int(.75*ref.k))]
    agent.fit([ref, small, fine, coarse])
    base = agent.evaluate(ref)
    plans = []
    limits_list = ([("absolute", Limits(*args.budget))] if args.budget else
                   [(str(f), base.limits(f, args.tail_factor)) for f in args.factors])
    for factor, limits in limits_list:
        keys = dict(space=name, seed=seed, factor=factor)
        winner, selected = choose(agent, ref, fine, coarse, limits, args.width, events, keys)
        plans.append((keys, limits, winner, selected))

    # Freeze ALL choices before seeing a test coordinate.
    test = surface.sample("test", args.test, args.device)
    for keys, limits, tag, selected in plans:
        factor = keys["factor"]
        prefix = dict(**keys, limit_local=limits.local, limit_routed=limits.routed,
                      limit_tail=limits.tail)
        for mode, layout in (("link", ref), ("forest", small), ("adaptive", selected)):
            if layout is None:
                rows.append({**prefix, "mode": mode, "source": "infeasible", "val_ok": 0})
                continue
            topology = top.audit(layout)
            model = agent.model(layout)
            v = agent.evaluate(layout)
            v2 = evaluate_model(model, val, top)
            if not np.allclose(list(asdict(v).values()), list(asdict(v2).values()),
                               atol=1e-7, rtol=1e-5):
                raise RuntimeError("stale validation cache")
            result = evaluate_model(model, test, top)
            passed = limits.risk(v) <= 1
            if mode == "adaptive" and not passed:
                raise RuntimeError("infeasible layout returned")
            source = tag if mode == "adaptive" else mode
            row = dict(**prefix, mode=mode, source=source, k=layout.k,
                       params=sum(p.numel() for p in model.parameters()),
                       edges=count_cells(layout.cells)[1],
                       betti="-".join(map(str, topology)),
                       ordinary_ok=int(betti(ordinary(layout.cells)) == topology),
                       val_ok=int(passed), test_ok=int(limits.risk(result) <= 1),
                       val_risk=limits.risk(v), test_risk=limits.risk(result),
                       **{"val_"+k: z for k,z in asdict(v).items()},
                       **{"test_"+k: z for k,z in asdict(result).items()},
                       experts_trained=len(agent.weights),
                       groups=";".join(" ".join(map(str, g)) for g in layout.groups))
            rows.append(row)
            if mode == "adaptive" and (args.save_all or
                                      (seed == args.seed and factor == args.save_factor)):
                filename = args.out / "models" / f"{name}_{seed}_{factor}.pt"
                meta = {**keys, "limits": asdict(limits), "source": source,
                        "faces": surface.faces, "vertices": surface.vertices.tolist(),
                        "betti": topology, "validation": asdict(v)}
                model.save(filename, meta)
                loaded, _ = ChartAE.load(filename, args.device)
                with torch.no_grad():
                    probe = test.x.flatten(0, 1)[:80]
                    torch.testing.assert_close(model(probe), loaded(probe))
        print(name, seed, factor, 'K link/forest/adaptive', ref.k, small.k,
              selected.k if selected else '-', tag, 'fit', len(agent.weights),
              'elapsed', round(time.perf_counter()-start_time, 2), flush=True)


def save_rows(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--spaces", nargs="+", choices=list(TARGET), default=list(TARGET))
    cli.add_argument("--seed", type=int, default=100)
    cli.add_argument("--seeds", type=int, default=1)
    cli.add_argument("--steps", type=int, default=480)
    cli.add_argument("--gate-steps", type=int, default=700)
    cli.add_argument("--hidden", type=int, default=16)
    cli.add_argument("--width", type=int, default=4)
    cli.add_argument("--train", type=int, default=32)
    cli.add_argument("--val", type=int, default=48)
    cli.add_argument("--test", type=int, default=64)
    alternative = cli.add_mutually_exclusive_group()
    alternative.add_argument("--factors", type=float, nargs="+", default=[1.1])
    alternative.add_argument("--budget", type=float, nargs=3, metavar=("LOCAL","ROUTED","TAIL"))
    cli.add_argument("--tail-factor", type=float, default=1.25)
    cli.add_argument("--device", choices=["cpu","cuda"], default="cpu")
    cli.add_argument("--out", type=Path, default=Path("rerun"))
    cli.add_argument("--save-all", action="store_true")
    args = cli.parse_args()
    if min(args.seeds, args.steps, args.gate_steps, args.hidden, args.width) <= 0 or args.seed < 0:
        cli.error("positive trial counts and nonnegative seed required")
    if len(set(args.spaces)) != len(args.spaces) or len(set(args.factors)) != len(args.factors):
        cli.error("duplicate spaces or factors")
    args.save_factor = "absolute" if args.budget else str(1.1 if 1.1 in args.factors else args.factors[0])
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    meta = dict(**vars(args), python=platform.python_version(), numpy=np.__version__,
                torch=str(torch.__version__))
    (args.out/"config.json").write_text(json.dumps(meta, default=str, indent=2), encoding="utf-8")
    rows, events = [], []
    for name in args.spaces:
        for seed in range(args.seed, args.seed+args.seeds):
            run_one(args, name, seed, events, rows)
            save_rows(args.out/"metrics.csv", rows)
            save_rows(args.out/"events.csv", events)


if __name__ == "__main__":
    main()

