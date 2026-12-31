"""Evaluation only. The expected homology is never passed to the estimator."""
from pathlib import Path
import argparse
import csv
if __package__:
    from .cover import fit_cover
    from .examples import points
else:
    from cover import fit_cover
    from examples import points

EXPECTED = dict(circle=(1,1,0), sphere=(1,0,1), torus=(1,2,1), flat=(1,2,1), disk=(1,0,0))


def run(out, repetitions):
    out.parent.mkdir(exist_ok=True, parents=True)
    writer = None
    with out.open("w", encoding="utf8", newline="") as f:
        for shape, n, noise in [("circle",1200,0.), ("sphere",3000,0.), ("torus",3000,0.),
                                ("torus",1200,0.), ("torus",3000,.03), ("flat",3000,0.), ("disk",3000,0.)]:
            matches = 0
            for seed in range(40, 40+repetitions):
                cloud = points(shape,n,seed,noise)
                c = fit_cover(cloud)
                r = c.report
                ok = r["betti"] == EXPECTED[shape]
                matches += int(ok)
                row = dict(shape=shape, n=n, noise=noise, seed=seed,
                           latent=r["latent"], charts=r["charts"], scale=r["scale"],
                           coverage=r["coverage"], betti="-".join(map(str,r["betti"])),
                           match=int(ok), plateau=r["plateau"], disconnected=r["disconnected"],
                           intersections=len(r["overlaps"]), warnings=" | ".join(r["warnings"]))
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
            print(shape,n,noise,matches,"/",repetitions, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("benchmark.csv"))
    p.add_argument("--repetitions", type=int, default=10)
    a = p.parse_args()
    run(a.out, a.repetitions)

