# Good Cover — Learning local charts from point clouds

[日本語](README.md) · **English**

How far can we reduce the number of local coordinate systems needed to represent a space while preserving its topology and keeping reconstruction error within a given budget? This project studies the question in three stages, from a merge criterion for known covers to a PyTorch chart autoencoder (CAE) trained on point coordinates alone.

**[Start with the point cloud guide](atlas_cloud/README.en.md)** to use your own data. The estimator chooses centers and radii using distances on a nearest-neighbor graph. It requires no mesh, membership labels, or target Betti numbers.

![Two charts share 318 of the 4,200 training points on a torus. All training points belong to at least one chart.](atlas_cloud/results/coverage.en.png)

The left panel shows the two charts with the largest overlap in a training set drawn from a 6,000-point torus. The right panel counts how many of the 51 initial charts contain each training point.

## Research notes and experiments

| Stage | Question | Reproduction guide | Measurements |
|---|---|---|---|
| 01 · [Intersection components and the multinerve](atlas/research.en.md) | Which intersections must we track to avoid losing holes during a merge? | [NumPy](atlas/README.en.md) | [Merge results](atlas/results/summary.csv) |
| 02 · [Splitting and merging under error constraints](atlas_torch/REPORT.en.md) | How many charts can a CAE on a known mesh save within a reconstruction budget? | [PyTorch](atlas_torch/README.en.md) | [Results by setting](atlas_torch/results/summary.csv) |
| 03 · [Estimating a cover from coordinates](atlas_cloud/REPORT.en.md) | How often does the estimated nerve recover the expected Betti numbers at different sample sizes? | [Point clouds](atlas_cloud/README.en.md) | [All 70 trials](atlas_cloud/results/benchmark.csv) |

Each directory runs independently and contains the module versions used in that stage. All sample data are synthetic. The `results/` directories contain the measurements and, where applicable, trained models.

## Try the point cloud pipeline

Activate a Python 3.12 virtual environment and run these commands from the repository root. We tested the pipeline on CPU.

~~~sh
cd atlas_cloud
python -m pip install -r requirements.txt
python cloud.py --input torus6000.csv --out my_cover
python plot_cover.py my_cover --lang en --out my_cover/coverage.png
~~~

Cover estimation alone requires NumPy and SciPy. Using all 6,000 points gives 64 charts in the supplied example. Inspect `my_cover/membership.csv` for each point’s chart IDs and weights, and `my_cover/cover.json` for Betti numbers and warnings.

To fit a cover on the training split and adapt the charts during CAE training, run the following from the same directory. Choose a new or empty output directory.

~~~sh
python cloud.py --input torus6000.csv --cae --out my_train
python predict.py my_train/cloud.pt --input torus6000.csv --out reconstructed.csv
~~~

For inference with the supplied checkpoint, replace `my_train/cloud.pt` with `results/torus6000/cloud.pt`. This example reconstructs the entire input. See [training.json](atlas_cloud/results/torus6000/training.json) for the separate held-out test results.

## Findings and limitations

- **Known meshes.** We capped local and routed mean squared error (MSE) at 1.10 times the corresponding baseline validation values and the worst 5% mean at 1.25 times its baseline. The adaptive method met all three test limits in 57 of 60 trials. In 13 of those 57, it also used fewer charts than the baseline.
- **Point clouds.** All 70 trials covered every point. The estimated Betti numbers matched the targets in 60 trials. On the torus in three-dimensional space, the match count rose from 1/10 at 1,200 points to 10/10 at 3,000 points. Full sample coverage alone cannot establish that every nonempty finite intersection in the underlying space is contractible.
- **Point clouds with a CAE.** On the 6,000-point torus, the method reduced 51 charts to 6 and preserved multinerve Betti numbers (1, 2, 1). Local test MSE exceeded its limit by about 2.39%. In the [4,200-point run](atlas_cloud/results/torus4200/training.json), the model met the error budget, but the second homology class missing from the initial estimate remained missing.

## Verify the results

In `atlas_cloud`, run the 20 tests, including the mesh regression tests, and repeat the benchmark with 10 trials for each of 7 settings.

~~~sh
python -m unittest discover -v
python benchmark.py --out rerun_benchmark.csv
~~~

Compare the output with the [recorded trials](atlas_cloud/results/benchmark.csv). Floating-point rounding and the order of tied neighbors can vary across environments.
