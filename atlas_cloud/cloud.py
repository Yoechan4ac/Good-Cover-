"""Build a cover from CSV/NPY coordinates, optionally run adaptive PyTorch training."""
from pathlib import Path
from dataclasses import dataclass, asdict
import argparse
import csv
import json
import numpy as np
from scipy.spatial import cKDTree
if __package__:
    from .cover import fit_cover, read_points
else:
    from cover import fit_cover, read_points


def split_rows(points, seed):
    """Split distinct locations, never placing duplicate coordinates in different splits."""
    _, inverse = np.unique(points, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    n = int(inverse.max())+1
    if n < 12:
        raise ValueError("--cae requires at least 12 distinct points")
    n_hold = max(1, round(.15*n))
    order = np.random.default_rng(seed).permutation(n)
    codes = np.zeros(n, dtype=int)
    codes[order[:n_hold]] = 1
    codes[order[n_hold:2*n_hold]] = 2
    return codes[inverse]


def save_tables(folder, points, cover, split):
    nearest = cKDTree(cover.points)
    distances, ids = nearest.query(cover.transform(points), k=1)
    with (folder/"membership.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row","split","nearest_train_id","distance","n_charts","charts","weights"])
        for i, v in enumerate(ids):
            charts = np.flatnonzero(cover.active[v])
            w.writerow([i, ["train","val","test"][split[i]], v, distances[i]*cover.scale,
                        len(charts), " ".join(map(str,charts)),
                        " ".join(format(x,".10g") for x in cover.weights[v,charts])])
    with (folder/"landmarks.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["chart","train_id","radius","size"] + [f"x{i}" for i in range(points.shape[1])])
        for j, pos in enumerate(cover.landmarks):
            w.writerow([j,pos,cover.radius[j],cover.active[:,j].sum(),
                        *(cover.points[pos]*cover.scale+cover.center)])
    with (folder/"overlaps.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["charts","order","support","knn_components"])
        for row in cover.report["overlaps"]:
            w.writerow([" ".join(map(str,row["charts"])),len(row["charts"]),
                        row["support"],row["components"]])
    with (folder/"scales.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["charts","scale","max_order","admissible","betti","span","chosen"])
        for m, data in cover.report["scans"].items():
            for row in data:
                w.writerow([m,row["scale"],row["order"],int(row["admissible"]),
                            "-".join(map(str,row.get("betti",[]))),row["span"],
                            int(int(m)==cover.report["charts"] and row.get("selected",False))])


@dataclass
class CloudSample:
    x: object
    weights: object
    active: np.ndarray
    nearest: np.ndarray


@dataclass
class CloudMesh:
    vertices: np.ndarray
    faces: list
    latent: int
    seed: int
    name: str = "cloud"


def samples(cover, heldout=None, device="cpu"):
    import torch
    if heldout is None:
        z = cover.points
        ids = np.arange(len(z))
    else:
        z = cover.transform(heldout)
        ids = cKDTree(cover.points).query(z, k=1)[1]
    def tensor(x):
        return torch.tensor(x[:,None,:], dtype=torch.float32, device=device)
    return CloudSample(tensor(z), tensor(cover.weights[ids]), cover.active[ids], ids)


def train_cloud(cover, val_points, test_points, args, *, verbose=True, score_features=None):
    import torch
    if __package__:
        from .control import Learner, Limits
        from .run import choose, evaluate_model, save_rows
        from .cae import ChartAE
    else:
        from control import Learner, Limits
        from run import choose, evaluate_model, save_rows
        from cae import ChartAE
    torch.set_num_threads(1)
    surface = CloudMesh(cover.points[cover.landmarks], cover.faces, cover.latent, args.seed)
    train = samples(cover, device=args.device)
    val = samples(cover, val_points, args.device)
    learner = Learner(surface, train, val, args.steps, args.gate_steps, args.hidden)
    top = learner.top
    if score_features is not None:
        # Optional training-only PCA projection for ranking merge proposals.
        # Experts, gates and validation still use the full feature vectors.
        top.samples = score_features[:, None, :]
    link = top.path("link")
    forest = top.path("forest")
    ref = link[min(link)]
    fine = forest[max(min(forest), min(top.n, ref.k+2))]
    coarse = forest[max(min(forest), int(.75*ref.k))]
    base = learner.evaluate(ref)
    limits = Limits(*args.budget) if args.budget else base.limits(args.factor,args.tail_factor)
    events = []
    src, selected = choose(learner, ref, fine, coarse, limits, args.width, events,
                           dict(seed=args.seed))
    save_rows(args.out/"events.csv", events)
    info = dict(source=src, seed=args.seed, betti=top.initial_betti,
                initial_charts=top.n, reference_charts=ref.k,
                reference_validation=asdict(base), limits=asdict(limits),
                trained_experts=len(learner.weights), units="normalized",
                ambient=int(cover.points.shape[1]), latent=cover.latent,
                input_scale=cover.scale, train_unique=len(train.x), val_unique=len(val.x),
                test_unique=len(test_points), steps=args.steps, gate_steps=args.gate_steps,
                hidden=args.hidden, width=args.width, torch=str(torch.__version__))
    if selected is not None:
        h = top.audit(selected)
        validation = learner.evaluate(selected)
        if limits.risk(validation)>1:
            raise RuntimeError("selected model violates validation budget")
        model = learner.model(selected)
        # Test points enter only after the choice is fixed.
        test = samples(cover, test_points, args.device)
        result = evaluate_model(model, test, top)
        info.update(final_charts=selected.k, groups=selected.groups, final_betti=h,
                    validation=asdict(validation), test=asdict(result),
                    validation_ratio=limits.risk(validation), test_ratio=limits.risk(result),
                    test_ok=bool(limits.risk(result)<=1))
        meta = dict(space="cloud", center=cover.center.tolist(), scale=cover.scale,
                    initial_betti=h, seed=args.seed, latent=cover.latent)
        model.save(args.out/"cloud.pt", meta)
        restored, _ = ChartAE.load(args.out/"cloud.pt", args.device)
        with torch.no_grad():
            x = test.x[:32,0]
            torch.testing.assert_close(restored(x), model(x))
        with (args.out/"final_membership.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["train_id","charts"])
            mask = np.column_stack([top.active(train,g) for g in selected.groups])
            for i, row in enumerate(mask):
                writer.writerow([i, " ".join(map(str,np.flatnonzero(row)))])
    (args.out/"training.json").write_text(json.dumps(info, indent=2, allow_nan=False),
                                           encoding="utf-8")
    if verbose:
        print("CAE",src,"initial",top.n,"reference",ref.k,"selected",info.get("final_charts"),
              "test ratio",info.get("test_ratio"))
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--header",action="store_true",help="skip one CSV header line")
    p.add_argument("--out",type=Path,default=Path("cloud_run"))
    p.add_argument("--neighbors",type=int)
    p.add_argument("--charts",type=int)
    p.add_argument("--dim",type=int)
    p.add_argument("--scale",type=float)
    p.add_argument("--cae",action="store_true",help="split rows first, then train a chart AE")
    p.add_argument("--seed",type=int,default=100)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--steps",type=int,default=480)
    p.add_argument("--gate-steps",type=int,default=700)
    p.add_argument("--width",type=int,default=4)
    p.add_argument("--hidden",type=int,default=16)
    p.add_argument("--factor",type=float,default=1.10)
    p.add_argument("--tail-factor",type=float,default=1.25)
    p.add_argument("--budget",type=float,nargs=3,metavar=("LOCAL","ROUTED","TAIL"))
    args = p.parse_args()
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        p.error("use a new or empty --out directory to avoid mixing results")
    if min(args.steps,args.gate_steps,args.width,args.hidden)<1 or args.seed<0:
        p.error("invalid training configuration")
    try:
        x = read_points(args.input,args.header)
        split = split_rows(x,args.seed) if args.cae else np.zeros(len(x),dtype=int)
        cover = fit_cover(x[split==0],neighbors=args.neighbors,charts=args.charts,
                          dim=args.dim,scale=args.scale)
    except (ValueError, OSError) as e:
        p.error(str(e))
    cover.save(args.out)
    save_tables(args.out,x,cover,split)
    report = cover.report
    print({key:report[key] for key in ("unique_rows","neighbors","latent","charts",
                                        "scale","coverage","betti","disconnected")})
    for note in report["warnings"]:
        print("Warning:",note)
    if args.cae:
        train_cloud(cover,np.unique(x[split==1],axis=0),np.unique(x[split==2],axis=0),args)


if __name__ == "__main__":
    main()

