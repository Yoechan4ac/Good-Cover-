# Estimate an initial cover from coordinates

[日本語](README.md) · **English** · [Project overview](../README.en.md) · [Results and limitations](REPORT.en.md) · [All 70 trials](results/benchmark.csv)

To use `cloud.pt` for compression and independent reconstruction, see the [feature codec guide](../docs/codec.en.md). The prediction CSV below is for inspecting the codes and reconstructions together.

This standalone version of the PyTorch chart autoencoder (CAE) includes a [cover estimator](cover.py) for point clouds. Supply coordinates alone. The estimator needs no mesh, chart memberships, intrinsic dimension, or target Betti numbers.

## Quick start

Run the commands in this directory with a Python 3.12 virtual environment active. We tested on Windows with Python 3.12.9, NumPy 2.2.6, SciPy 1.16.2, PyTorch 2.8.0+cpu, and Matplotlib 3.10.3. Cover estimation alone uses only NumPy and SciPy.

~~~sh
python -m pip install -r requirements.txt
python cloud.py --input torus6000.csv --out my_cover
python plot_cover.py my_cover --lang en --out my_cover/coverage.png
~~~

Use a new or empty directory for `--out` in [cloud.py](cloud.py). The program leaves your input unchanged. Use `--lang en` with `plot_cover.py` for English labels on any system. The default uses Japanese when Meiryo is available.

## Use your own points

Supply one point per row, with numeric coordinates only. Use comma-separated CSV and add `--header` if the first row contains column names. You can also pass a real-valued N × D array in `.npy` format. Any ID, class, color, or timestamp column will enter the distance calculation. Remove such columns unless they are intended features.

Inputs must be finite and real, with no missing values. After deduplication, the minimum is 8 distinct points for cover estimation and 12 for the CAE. These are computational minimums. Topology recovery may require many more points.

~~~sh
python cloud.py --input points.csv --out out_cover
python cloud.py --input points.npy --cae --out out_train
python predict.py out_train/cloud.pt --input unseen.csv --out reconstructed.csv
~~~

- Cover-only mode uses every point. With `--cae`, duplicate coordinates stay together and distinct locations split approximately 70% / 15% / 15% into training, validation, and test sets. Only training points determine the initial cover. This can change the chart count for the same input.
- Pass a headerless `unseen.csv` with the same column order and units used for training. The saved model applies the training mean and scale, then reconstructs in the original units. Output columns give the selected chart ID, latent coordinates, reconstructed coordinates, and per-point mean squared error (MSE) across coordinates.
- Use `cloud.py` for unknown point clouds. The earlier mesh experiment in `run.py` provides shared training functions and a comparison with known meshes.

## Python API

~~~python
import numpy as np
from cover import fit_cover, PointCover

x = np.loadtxt("torus6000.csv", delimiter=",")
cover = fit_cover(x)
print(cover.report["betti"], cover.report["warnings"])
print(cover.membership.shape)  # input rows × initial charts
print(cover.faces[:3])        # maximal simplices supported by shared points
cover.save("saved_cover")

saved = PointCover.load("saved_cover")
mask, weights, distance = saved.extend(x[:10])
~~~

`extend` copies memberships and weights from the nearest training point. It returns distances in the original units. Inspect `distance` for outliers because even distant points receive assignments. This operation leaves the fitted nerve unchanged and runs independently of the learned gate.

## How the estimator works

1. Collapse identical rows, subtract the training mean, and divide all coordinates by the root mean squared distance from that mean. This preserves relative axis scales. Convert features with incompatible units before fitting.
2. Construct a symmetric Euclidean k-nearest-neighbor graph. Include an edge if either endpoint selects the other. The default k is ⌈log₂ N⌉ + 2, clipped to 8–18 and capped at N − 1. Local PCA estimates dimension by taking the median number of components needed to explain 92% of the variance.
3. Pick an observed point near each connected component’s centroid, then add centers by farthest-point sampling with graph shortest-path distances. Keep separate components disconnected. The default center counts are roughly 0.8, 1, and 1.25 times ⌈√N⌉, with adjustments for small samples and a usual cap of 64.
4. For each center, take the larger of the maximum distance to its assigned points and half the distance to the nearest other center. Multiply this base radius by factors from 1.05 to 1.70 in steps of 0.05. Each point lies in at least its nearest center’s ball.
5. Build the nerve from observed membership sets and their subsets. Three pairwise overlaps form a filled triangle only if an observed point belongs to all three charts. Compute Betti numbers over F₂ for each radius factor.
6. For each center count, favor agreement with the graph’s component count, a long interval of identical Betti numbers, proximity to its midpoint, and few maximal simplices supported by a single point. Across center counts, prioritize component agreement, votes for the same Betti numbers, and interval length. A stable estimate can still be wrong.
7. Let t be the graph distance to a center divided by its selected radius. Assign weight exp(−2t²) inside the ball and zero outside. Normalize across charts at each point and train the gate against these weights.

### Parameters

| Example | Effect |
|---|---|
| `--neighbors 12` | Fix the number of graph neighbors. |
| `--charts 40` | Fix the initial center count. The final number of charts can change during training. |
| `--scale 1.35` | Fix a radius factor ≥ 1. This disables the comparison across radii. |
| `--dim 2` | Set the dimension for local autoencoders and PCA. |
| `--seed 100` | Set the seed for splitting and neural network training. |
| `--width 4` | Evaluate at most four candidates per update. |
| `--steps 480 --gate-steps 700` | Set update counts for each local autoencoder and the gate. |
| `--factor 1.10 --tail-factor 1.25` | Set the relative limits for the two mean errors and the worst 5% mean. |
| `--budget 0.02 0.01 0.06` | Override the factors with absolute limits in normalized coordinates, in order of local MSE, routed MSE, and worst 5% mean. |
| `--device cpu` | Use the tested CPU configuration. CUDA is available via `cuda` on compatible systems and was untested here. |

To control the cost of enumerating intersections of every order, the estimator rejects a candidate cover if any point belongs to eight or more charts. It keeps all intersections of each accepted cover. If every candidate fails, automatic mode retries with about 75% as many centers and records a warning. A fixed center count with no admissible candidate raises an error. With K centers the distance array has size N × K, and the graph is sparse. Monitor memory and runtime on large or high-dimensional inputs.

## Outputs

| File | Contents |
|---|---|
| `membership.csv` | Each original row’s split, nearest training ID and distance, plus space-separated initial chart IDs and weights in matching order |
| `landmarks.csv` | Center coordinates, graph radii in original units, and training counts |
| `overlaps.csv` | Point support and number of connected components in the graph induced by each nonempty intersection |
| `scales.csv` | Center and radius candidates, Betti numbers, maximum order, stable interval length, and selection flags |
| `cover.json` and `cover.npz` | Estimates, warnings, maximal simplices, normalized training points, memberships, weights, and row mappings |
| `training.json` | CAE settings, initial and final Betti numbers, error budgets, and test results |
| `final_membership.csv` and `events.csv` | Final memberships and the split and merge history |
| `cloud.pt` | Model weights, groups of initial charts, and normalization parameters when a model meets the validation budget |

IDs are zero-based. `train_id` indexes unique training points in lexicographic order. Join `membership.csv` on `nearest_train_id` to `final_membership.csv` on `train_id` to recover final assignments for original rows. Multiply an MSE from `training.json` by `input_scale` squared to express it in original units.

## Tests and reproduction

~~~sh
python -m unittest discover -v
python benchmark.py --out rerun_benchmark.csv
python cloud.py --input sphere3000.csv --cae --out rerun_sphere
python cloud.py --input torus4200.csv --cae --out rerun_torus4200
python cloud.py --input torus6000.csv --cae --out rerun_torus6000
python plot_cover.py rerun_torus6000 --lang en --out rerun_torus6000/coverage.en.png
~~~

The demo CSVs come from `examples.py` with `--seed 27`, `--shape sphere` or `--shape torus`, and `--n` matching the filename. The 20 tests cover duplicate rows, disjoint components, spurious triple intersections, retries for dense overlaps, saving and loading, CAE integration, and regressions from the mesh version.
