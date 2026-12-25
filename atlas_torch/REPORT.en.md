# How many charts can we save under an error budget?

[日本語](REPORT.md) · **English** · [Project overview](../README.en.md) · [Reproduction guide](README.en.md)

**Research note 02 · PyTorch implementation and preliminary experiments**

Starting from a cover built on a known mesh, we trained a local autoencoder (AE) for each new region proposed by a split or merge. Under the main setting, the adaptive method saved an average of 0.5 charts on both the sphere and the torus. It used fewer charts and met all three error limits on unseen points in 8 of 20 sphere trials and 5 of 20 torus trials. The chart count on the circle stayed the same.

## 1. Implementation

1. **Train a gate.** A network predicts weights over the original vertices from input coordinates, using training points’ barycentric coordinates as targets. Sum the predicted probabilities over each chart’s vertices and select the chart with the highest sum. A split or merge changes how we group the probabilities. Inference requires only coordinates.
2. **Fit local AEs.** Center the training points in each region and fit a fully connected D → 16 → d → 16 → D network with tanh hidden layers. D is the input dimension. The latent dimension d is 1 for the circle and 2 for surfaces. Use Adam for 480 updates with batches of 64. The learning rate drops from 0.005 to 0.001 for the final 20% of updates. The gate has two hidden layers of width 64 and trains for 700 updates.
3. **Split when errors are high.** Prioritize charts with large total local error. Start from a high-error vertex and a vertex farthest from it in graph distance. Compare a partition by distance to these vertices with a split into children from the merge history. Rebuild all regions from the original open stars through admissible merges. Evaluate up to four proposals that pass independent checks. Greedy replay can miss valid partitions.
4. **Merge within budget.** Enumerate adjacent pairs with exactly one overlap component whose bipartite multigraphs are forests for every other intersection. Compare up to four proposals in increasing order of local PCA error on the training set. Accept a merge only when all three errors stay within their limits. The [topological criterion](../atlas/research.en.md) is checked separately.
5. **Save the selected model.** Train new regions independently and reuse weights for identical regions. Keep the gate and unchanged regions fixed. Rejected candidates leave the existing weights and memberships intact. Only models within the validation budget are eligible.

The outer search changes the cover and the inner PyTorch training step fits local models for each candidate. Backpropagation stops at the discrete choice of split or merge. This implementation explores that design independently of any specific published CAE implementation.

## 2. Error limits and stopping rules

| Metric | Definition | Main limit |
|---|---|---:|
| Local MSE | Average per-coordinate squared error over all charts containing a point, then average over points | Reference validation value × 1.10 |
| Routed MSE | Mean per-coordinate squared error using the single chart selected by the gate | Reference validation value × 1.10 |
| Worst 5% mean | Mean of the largest 5% of per-point local errors | Reference validation value × 1.25 |

The reference merges candidates in PCA order under the ordinary link condition until no further merge is admissible. Fix all three limits for the same space and seed. Let R be the maximum of the three error-to-limit ratios. Eligibility requires R ≤ 1. Users can also specify absolute limits.

**Two starting states.** Along the topology-only merge path, take one state with two more charts than the reference and one with 75% of the reference count rounded down, bounded below by the terminal count. If validation R exceeds 1, first try splits that strictly lower R. Intermediate states may exceed budget. The repair fails if progress stops. Once feasible, the search considers admissible merges only. Each phase moves the count in one direction, preventing cycles.

Compare the two feasible endpoints and the reference if eligible. Choose the fewest charts, breaking ties by lower R. With relative factors of at least 1 the reference is eligible by construction, which guarantees validation feasibility and a count no higher than the reference. Absolute budgets may have no feasible solution.

## 3. Results

We used 14 vertices for the circle, 18 for the sphere, and 36 for the torus. Seeds 100–119 varied vertex placement or grid diagonals. The torus was a product of two circles in four dimensions. For each seed and maximal simplex, we independently generated 32 training, 48 validation, and 64 test points in its interior. We evaluated the test set only after model selection across factors. Meshes, samples, and training code differ from stage 01.

### Main setting

The error columns show means over the test runs. The final column counts trials meeting all three test limits.

| Space | Method | Mean charts | Local MSE | Routed MSE | Worst 5% mean | All limits met |
|---|---|---:|---:|---:|---:|---:|
| Circle | Link reference | 3.00 | 0.002721 | 0.001800 | 0.013311 | 20/20 |
| Circle | Topology only | 2.00 | 0.006937 | 0.004642 | 0.036847 | 0/20 |
| Circle | Adaptive | 3.00 | 0.001998 | 0.001301 | 0.009752 | 20/20 |
| Sphere | Link reference | 4.00 | 0.013479 | 0.009757 | 0.048777 | 20/20 |
| Sphere | Topology only | 3.00 | 0.019358 | 0.013376 | 0.063264 | 1/20 |
| Sphere | Adaptive | 3.50 | 0.012941 | 0.008933 | 0.046917 | 18/20 |
| Torus | Link reference | 8.75 | 0.011351 | 0.006980 | 0.050279 | 20/20 |
| Torus | Topology only | 3.40 | 0.073726 | 0.051558 | 0.247066 | 0/20 |
| Torus | Adaptive | 8.25 | 0.010932 | 0.006812 | 0.045758 | 19/20 |

The adaptive method met the limits in 60/60 validation trials and 57/60 test trials. On the sphere, local MSE exceeded its limit by about 0.56% at seed 104 and 0.52% at seed 113. On the torus, routed MSE exceeded its limit by about 1.39% at seed 110. The reference met the test limits in 60/60 trials. Test performance carries no mathematical guarantee.

**Savings and error together.** The adaptive method used fewer charts in 16 of 60 trials. Thirteen of those 16 also met the test budget. On the torus the mean parameter count, including the gate, fell from 8,832.5 to 8,717.5. Inference cost need not scale proportionally with chart count. Training several candidates during the search may also increase total training time.

### Which operations ran?

Across both starting states under the main setting, the search accepted 93 splits and 145 merges. It rejected 580 merge candidates for exceeding budget. The selected paths contained 17 splits and 112 merges. These counts exclude the merges used to initialize each search.

For torus seed 100 the fine start went from 11 to 10 to 9 charts. The coarse start split from 6 to 7, 8, and 9 charts. The respective R values after each split were approximately 2.034, 1.245, and 0.909. The first two were intermediate repair states. The selected result was the 9-chart model from the fine start.

### Sensitivity to the budget

Each cell reports the adaptive mean chart count followed by the number of trials meeting all test limits out of 20. The worst 5% mean limit stayed at 1.25 times its reference value.

| Local and routed MSE factor | Circle | Sphere | Torus |
|---|---:|---:|---:|
| 1.00× | 3.00 / 14 | 3.85 / 16 | 8.45 / 12 |
| 1.10× | 3.00 / 20 | 3.50 / 18 | 8.25 / 19 |
| 1.25× | 3.00 / 20 | 3.50 / 19 | 7.90 / 19 |

The same 20 seeds were reused across factors, so comparisons are paired. The three settings do not provide 60 independent seeds per space. Each budget triggered a separate greedy search. A looser limit can change the search path and need not reduce the count in every trial.

## 4. Topology and limitations

Every returned model matched the target multinerve Betti numbers over F₂ for the circle (1, 1, 0), sphere (1, 0, 1), and torus (1, 2, 1). We independently checked connected components and holes in each intersection using the original mesh. For the adaptive method in the main setting, the ordinary nerve matched in 20 circle trials, 9 sphere trials, and 11 torus trials.

The guarantee concerns regions formed by exact unions of known initial open stars. The gate chooses one chart per input even where several regions overlap. The topology of this hard assignment, the latent space, and the reconstructed point cloud remains outside the guarantee.

Search cost and total parameter count differed across methods. Repeated validation-set use may also influence model selection. Future comparisons should use fresh seeds, independent final evaluation samples, and matched search budgets. They should measure routing errors separately from topological errors in the cover.

See the [implementation guide](README.en.md) for code, weights, settings, and reproduction commands.
