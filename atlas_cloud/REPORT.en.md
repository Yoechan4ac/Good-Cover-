# Evaluating initial covers estimated from point clouds

[日本語](REPORT.md) · **English** · [Project overview](../README.en.md) · [Reproduction guide](README.en.md)

**Research note 03 · Sample coverage and topology recovery**

We estimated chart memberships and weights from coordinates without providing a mesh or ground-truth labels. Every point belonged to at least one chart in every trial. Even with full coverage, the nerve sometimes had the wrong number of holes. The most frequent failures occurred on a sparsely sampled torus in three-dimensional space.

![Projection of the two charts with the largest overlap, alongside the distribution of membership counts](results/coverage.en.png)

The figure shows a planar projection of the 4,200 training points used to fit the cover in the 6,000-point example. The two charts on the left share 318 points, shown in purple. The right panel summarizes membership across all 51 initial charts.

## Cover estimation alone

We ran 10 trials per setting with seeds 40–49. Only after constructing the cover did we compare its Betti numbers with those of the generating shape. The comparison lives in [benchmark.py](benchmark.py). The estimator receives no target Betti numbers, surface name, generating parameters, or true intrinsic dimension.

| Shape | Points | Target Betti numbers | Exact matches |
|---|---:|---|---:|
| Circle | 1,200 | (1, 1, 0) | 10/10 |
| Sphere | 3,000 | (1, 0, 1) | 10/10 |
| Torus in 3D | 3,000 | (1, 2, 1) | 10/10 |
| Torus in 3D | 1,200 | (1, 2, 1) | 1/10 |
| Same torus with Gaussian noise, standard deviation 0.03 per coordinate | 3,000 | (1, 2, 1) | 10/10 |
| Product of two unit circles in 4D | 3,000 | (1, 2, 1) | 9/10 |
| Disk | 3,000 | (1, 0, 0) | 10/10 |

**The estimates matched in 60 of 70 trials.** We used coefficients in F₂ and counted any additional nonzero higher Betti numbers as a mismatch. The noisy trials used the clean shape as the target. The 3D torus had major radius 2 and minor radius 1. Sampling the two angles independently and uniformly gives nonuniform surface density. Settings that share seeds can be dependent. The overall fraction describes these [70 trials](results/benchmark.csv) and does not estimate the success rate for arbitrary point clouds.

## Adaptive charts and PyTorch training

We split the data approximately 70% / 15% / 15% for training, validation, and testing. Only the training points determined normalization and the initial cover. For local MSE on validation and test points, we inherited memberships from the nearest training point. For routed MSE, a learned gate selected a chart from the coordinates.

The reference was the model at the stopping point of the link condition. We set the local and routed MSE limits to 1.10 times the corresponding reference validation values. The mean of the largest 5% of local errors had a limit of 1.25 times its reference value.

| Input | Training points | Initial → final charts | Initial and final Betti numbers | Maximum test error ratio |
|---|---:|---:|---|---:|
| [Sphere, 3,000 points](results/sphere3000/training.json) | 2,100 | 37 → 4 | (1, 0, 1) | 0.906 |
| [Torus, 4,200 points](results/torus4200/training.json) | 2,940 | 64 → 7 | (1, 2, 0) | 0.905 |
| [Torus, 6,000 points](results/torus6000/training.json) | 4,200 | 51 → 6 | (1, 2, 1) | 1.024 |

The maximum ratio is the largest of the three errors divided by their respective limits. A value at or below 1 means all three limits held. The initial counts precede any merges. The link condition alone stopped at 4, 9, and 9 charts, respectively.

- **Sphere.** The initial Betti numbers were correct and all three test errors stayed within budget.
- **4,200-point torus.** The model met the error budget. The initial estimate missed the second homology class, and the later topology-preserving operations retained the erroneous value β₂ = 0.
- **6,000-point torus.** The Betti numbers were correct. Local test MSE reached 0.014416 against a limit of 0.014080, an excess of about 2.39%. Routed MSE and the worst 5% mean remained within budget.

These three examples differ in more than sample size. The [cover-only run](results/cover_only/cover.json) used all 6,000 points and produced 64 initial charts.

## Scope of the guarantees

- **Sample coverage.** Each center’s radius reaches at least the farthest point assigned to it by the nearest-center rule on the graph. Validation and test points inherit training memberships, so even points far from the training distribution receive an assignment.
- **Topological checks.** We work with the abstract nerve constructed from observations. Starting from its open stars, we apply the forest test and update the multinerve. A split requires a sequence of admissible merges from the initial state. For accepted moves we recheck the initial Betti numbers and consistency with the simplices derived from observations.
- **Good-cover status of the underlying space.** In 60 of the 70 trials, the neighbor graph induced by the points in at least one intersection was disconnected. Sparse sampling can cause this even when the true intersection is connected. Conversely, a connected graph cannot certify contractibility. The good-cover assumption remains unverified.
- **Assessing uncertainty.** Check `warnings` in `cover.json`, nearby radius settings in `scales.csv`, and `support` and `knn_components` in `overlaps.csv`. If a single point supports an intersection or different center counts yield different estimates, repeat the analysis with another sample or neighbor count before drawing conclusions.

The [point cloud guide](README.en.md) lists commands, parameters, and output formats.
