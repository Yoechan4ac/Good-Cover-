# Chart autoencoders under reconstruction error constraints

[日本語](README.md) · **English** · [Project overview](../README.en.md) · [Results and limitations](REPORT.en.md)

This experiment trains local autoencoders and a gate in PyTorch, then splits and merges charts according to validation errors. Training, topological checks, and local error evaluation use a known triangulation and the generating face of each sample. At inference time the model needs only coordinates.

[Summary across settings](results/summary.csv) · [Torus trials](results/torus/metrics.csv) · [Candidate decisions](results/torus/events.csv)

## Quick start

Run the following in this directory with a Python 3.12 virtual environment active. We tested on Windows with Python 3.12.9, PyTorch 2.8.0+cpu, and NumPy 2.2.6. The program generates the training data.

~~~sh
python -m pip install -r requirements.txt
python predict.py results/torus/models/torus_100_1.1.pt --out predictions.csv
python test_dynamic.py
python run.py --spaces torus --seed 100 --seeds 1 --out demo
python summarize.py demo
~~~

For CUDA, install a compatible build of PyTorch and pass `--device cuda`. We measured performance on CPU only.

## Set the error budget

- The defaults are `--factors 1.1 --tail-factor 1.25`. For each seed the baseline is the cover where the ordinary link condition stops. The local and routed MSE limits are 1.10 times their respective baseline validation values. The mean of the largest 5% of local errors can reach 1.25 times the baseline.
- Use `--budget` to supply absolute limits in order of local MSE, routed MSE, and worst 5% mean. Use it separately from `--factors`. The example below may be infeasible on some inputs.
- `--width` caps the number of candidates trained and compared per update. `--steps` and `--gate-steps` control the update counts for each local autoencoder and the gate. Defaults are 4 candidates, 480 steps, and 700 steps.
- Use a separate `--out` directory for each experiment. Reusing a directory can overwrite CSV files while leaving old checkpoints in place.

~~~sh
python run.py --spaces torus --budget 0.012 0.008 0.050 --out absolute
python run.py --spaces sphere --factors 1.0 1.1 1.25 --tail-factor 1.25 --save-all --out sensitivity
~~~

By default the program saves the adaptive model for the first seed at factor 1.1, or at the first factor if 1.1 is absent. Use `--save-all` to save adaptive models for every seed and factor. If the search finds no feasible model, `metrics.csv` records `source=infeasible` and the program skips the checkpoint for that setting. Validation limits do not guarantee performance on unseen points.

## Inference and transition maps

~~~python
import torch
from cae import ChartAE

model, meta = ChartAE.load("results/circle/models/circle_100_1.1.pt")
x = torch.tensor([[1., 0.], [0., 1.]])
with torch.no_grad():
    ids, z = model.encode(x)
    x_hat = model.decode(ids, z)
    print(ids, z, x_hat, model.probabilities(x))
    torch.testing.assert_close(x_hat, model(x))
~~~

- `ids` contains zero-based chart indices within the checkpoint. `model.groups[ids[i]]` lists the original vertices that make up the selected chart. Use `model.transition(z, src, dst)` on the overlap to compute E_dst(D_src(z)). Training imposes no invertibility or cocycle-error constraint on these transitions.
- `predict.py --input points.csv` expects finite numeric coordinates without a header. Use 2 columns for the circle, 3 for the sphere, and 4 for the torus. Match the training embedding and scale. Omitting `--input` generates test points on the same synthetic mesh. The output columns contain chart ID, latent coordinates, reconstructed coordinates, and per-point MSE.
- A checkpoint stores the learned gate, all active local autoencoders, chart-to-vertex assignments, and mesh metadata for inference. It omits rejected candidates and Adam optimizer state.

## Reproduce all runs

~~~sh
python run.py --spaces circle --seed 100 --seeds 20 --factors 1.0 1.1 1.25 --out rerun/circle
python run.py --spaces sphere --seed 100 --seeds 20 --factors 1.0 1.1 1.25 --out rerun/sphere
python run.py --spaces torus --seed 100 --seeds 20 --factors 1.0 1.1 1.25 --out rerun/torus
python summarize.py rerun
~~~

The supplied `results` directory contains raw measurements from these settings, using one CPU thread per process. Hardware, implementation details, and rounding can change the ordering of near ties. Check `config.json` in each results folder for the run configuration.

## Source files

| File | Role |
|---|---|
| `surfaces.py` | Meshes, barycentric coordinates, and independent training, validation, and test samples |
| `nerve.py` | Multinerve, link condition, forest test, and Betti numbers over F₂ |
| `topology.py` | Topology-preserving merges, local splits, replay from the initial cover, and independent checks |
| `cae.py` | Gate, local networks, latent coordinates, transitions, saving, and loading |
| `control.py` | Error budgets, split and merge search, and reuse of validation results and weights |
| `run.py` | Comparison of starting states, final evaluation, checkpoints, and decision logs |
| `predict.py` | Reconstruction from coordinates alone |
| `summarize.py` | Aggregation and consistency checks on error limits |
| `test_dynamic.py` | Eleven automated tests |

## Read the logs

`metrics.csv` has one row per space, seed, factor, and method.

- `link` uses the ordinary link condition. `forest` checks for cycles in component graphs. `adaptive` also enforces the error budget. `source` identifies `fine`, `coarse`, `reference`, or `infeasible`.
- `k` counts charts, `params` counts inference parameters in the gate and local networks, and `edges` counts multinerve edges. `betti` records multinerve Betti numbers. `ordinary_ok` indicates whether the ordinary nerve also matched. In `groups`, spaces separate original vertex IDs within a chart and semicolons separate charts.
- `val` and `test` identify the evaluation split. `local` and `routed` give the two MSEs, `tail` gives the worst 5% mean, and `hit` is the fraction of points contained in the chosen chart. `risk` is the largest error-to-limit ratio. A value at most 1 gives `ok=1`. `experts_trained` counts all local networks trained across settings for the same space and seed. Summing it over rows would double-count work.

In `events.csv`, `start` identifies the initialization, `move` the operation, `before` the prior count, and `candidate` the proposed count. A status of `applied` records an accepted move. `over_budget` marks a rejected merge and `not_selected` covers competing candidates or insufficient improvement. Audit rows recheck accepted moves. Exclude them when counting operations. `topology_blocked` counts excluded candidates during enumeration and can count the same pair more than once.

In `summary.csv`, `splits` and `merges` count moves across both searches. `selected_splits` and `selected_merges` count moves only along the selected path. `saved_and_test_ok` counts trials that used fewer charts than the baseline and met all three test limits.
