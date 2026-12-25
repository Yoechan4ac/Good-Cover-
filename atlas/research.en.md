# Which charts can we merge?

[日本語](research.md) · **English** · [Project overview](../README.en.md) · [Reproduction guide](README.en.md) · [Offline edition](research.en.html)

Merge criteria and preliminary experiments for atlas learning with connected components of intersections

**Research question.** When combining local coordinate systems, which overlap components must we keep separate to reduce the chart count without losing holes in the underlying space? Can we stop merging before reconstruction error exceeds a specified tolerance?

> **Preliminary finding.** For a known cover satisfying the assumptions below, the components of intersections and their inclusion maps determine whether a merge is admissible. On the torus, running the component-based rule to completion reduced the mean terminal count from 8.35 to 3.25 relative to the link rule, but local autoencoder error rose by a factor of about 7.7. The next question is how few charts suffice under a fixed error budget.

## 1. Two conditions on a cover

Here a chart is a region on which we learn local coordinates. A region is contractible if it can be continuously shrunk to a point within itself. Let X be a smooth manifold or the geometric realization of a finite simplicial complex. We assume a finite open cover in which every finite intersection has finitely many connected components. Connected components of open sets are open and path connected in this setting. The open sets under consideration have the homotopy type of CW complexes.

| Condition | Requirement on nonempty intersections | Information retained |
|---|---|---|
| Ordinary good cover | Each chart and every nonempty finite intersection are contractible. | The ordinary nerve has one simplex for each index set with nonempty intersection. |
| Componentwise condition | Each chart is contractible. In intersections of two or more charts, each connected component is contractible. | The multinerve records one simplex per component of each intersection, together with its face maps. |

[Paluzo-Hidalgo and Ike, 2026, Definition 2.1 and conclusion](https://arxiv.org/html/2602.22873v2) use the second condition and identify integration with cover learning as an open problem. The ordinary nerve can lose information when intersections are disconnected. For example, cover a circle by two open arcs whose intersection has two components. Two parallel edges between the two vertices form a circle. Collapsing them to a single edge gives an interval.

The distinction has a theoretical basis. [Fernández and Minian, Corollary 3.10](https://arxiv.org/pdf/1801.07235) relate component-sensitive nerves to the underlying space for covers of finite complexes by subcomplexes. [Ramras, Theorems 1.1 and 2.13](https://link.springer.com/article/10.1007/s00454-025-00809-3) treats settings including open covers. We apply these results to contractible components. Weak equivalence in all degrees together with CW homotopy type gives the homotopy equivalences used below.

## 2. Necessary and sufficient conditions for a merge

### 2.1. The link condition for ordinary good covers

Suppose we start with an ordinary good cover. Replace Uᵢ and Uⱼ by their union V, leaving all other regions fixed. For any subset S of the remaining indices, let U<sub>S</sub> denote the corresponding intersection. Set U<sub>S</sub> = X for empty S.

**Proposition 1.** The merged cover is an ordinary good cover if and only if the following implication holds for every S.

> If A = Uᵢ ∩ U<sub>S</sub> and B = Uⱼ ∩ U<sub>S</sub> are both nonempty, then A ∩ B is nonempty.

**Proof.** The only new intersections to check are V ∩ U<sub>S</sub> = A ∪ B. If one set is empty, the condition is preserved. If both are nonempty and disjoint, their union is disconnected. If they meet, A, B, and A ∩ B are all contractible, so the nerve theorem for two sets makes their union contractible as well. Taking S empty checks the overlap of the two charts themselves. □

On the ordinary nerve K this is the link condition Lk<sub>K</sub>(i) ∩ Lk<sub>K</sub>(j) = Lk<sub>K</sub>({i,j}). [Attali, Lieutier, and Salinas, Theorem 1](https://dattali.github.io/Publications/2012-ijcga-Blockers.pdf) show that the link condition suffices to preserve homotopy type under edge contraction. The necessity in Proposition 1 concerns the stronger requirement of preserving a good cover.

### 2.2. Intersections with several components

Suppose the cover satisfies the componentwise condition before the merge. For each S, take A and B as above and construct a bipartite multigraph G(S).

1. Use the connected components of A as left vertices and those of B as right vertices.
2. For each connected component of A ∩ B, add one edge joining the two vertices whose components contain it.
3. Keep isolated vertices and parallel edges. Two edges between the same pair of vertices form a cycle of length two.

**Proposition 2.** The merged cover satisfies the componentwise condition if and only if both requirements hold.

- G(∅) is a tree. Equivalently, Uᵢ ∩ Uⱼ has exactly one component.
- For every nonempty S, G(S) is a forest, meaning it has no cycles. The empty graph is allowed.

**Proof.** Cover A ∪ B by the connected components of A and B. Each component is open and contractible. Distinct components on the same side are disjoint. The intersection of two components on opposite sides is a disjoint union of contractible components. No triple intersection occurs. The multinerve of this cover is exactly G(S), so A ∪ B is homotopy equivalent to G(S). Every component of a finite graph is contractible precisely when the graph is a forest. The merged chart itself must also be connected. □

**Implementation.** Process the edges using disjoint sets. Reject a merge if both endpoints of an edge already belong to the same component. Otherwise join their components. The components of G(S) become the components of the new intersection. Updating the face maps at the same time lets us repeat the test after further merges. For one candidate, cycle detection uses a disjoint-set structure over the relevant vertices and edges, of total size L. For simplicity the prototype scans all index sets for each candidate. The running time depends on the number and order of intersections.

**Scope.** The proof assumes exact set unions. It does not cover changes to other regions during gate retraining, arbitrary splits, correctness of the initial cover, injectivity of learned coordinate maps, or attainment of a theoretical minimum chart count. Saving the entire previous cover makes a rollback to that state safe.

## 3. Counterexamples

### A tetrahedral boundary that passes all three original checks

Map the boundary of a tetrahedron to the sphere and take the open stars of vertices 0, 1, 2, and 3 as U₀, U₁, U₂, and U₃. The open star of a vertex consists of points whose barycentric coordinate at that vertex is positive. Every triple intersection is contractible and the fourfold intersection is empty.

The original proposal required a connected pairwise intersection, small cocycle error, and a transition close to a low-distortion affine map. **All three can hold simultaneously.** Pick a projection point on edge 23 outside U₀ ∪ U₁. Restrict the same stereographic projection to both charts. The transition is the identity and has zero distortion. Choosing ordinary coordinates on the other charts gives zero cocycle error for the exact transition maps.

| Operation | Intersections | Ordinary nerve β₂ | Multinerve β₂ |
|---|---|---:|---:|
| Start with four charts | Each triple intersection has one component. | 1 | 1 |
| Merge 0 and 1, leaving three charts | The remaining triple intersection has two components. | 0 | 1 |
| Also merge 2 and 3 | A loop appears inside the pairwise intersection. | 0 | 0 |

Proposition 1 rejects the first merge and Proposition 2 allows it. For the second merge, the intersection with the remaining chart produces two parallel edges, so Proposition 2 also rejects it. The final row shows the control in which we override that rejection. The underlying sphere stays the same.

### A defect invisible to global Betti numbers

Add vertex 4 as the apex of the cone on the same tetrahedral boundary. The space is a contractible 3-ball. Forcing both merges above leaves a hole with β₁ = 1 in the intersection of U₀ ∪ U₁ and U₂ ∪ U₃. Nevertheless, all positive-degree Betti numbers of the entire multinerve vanish, in agreement with the space. This motivated direct checks of every intersection using the original mesh. In the suspension, with an apex on each side, the same operations change β₃ from 1 to 0.

On the boundary S³ of a 4-simplex, we also found an example in which only the fourfold intersection splits into two components after the first merge. Checking up to triple intersections misses the next unsafe merge. Automated tests cover all these examples.

## 4. Preliminary experiments on known covers

### Design

We represented the circle by a 12-gon. For the sphere we subdivided each octahedron face into four triangles and projected the resulting 18 vertices onto the sphere. For the torus we triangulated a periodic 6 × 6 grid and embedded it in four dimensions as the product of two unit circles. Each vertex’s open star formed an initial chart. Each intersection is empty or the open star of a simplex, establishing an initial good cover. The mesh and memberships are known.

- Within each maximal simplex we drew uniform barycentric coordinates and projected onto the surface. We sampled 32 training points and 64 evaluation points independently per maximal simplex. The resulting distribution need not be uniform in surface area.
- Fit local PCA on each candidate union. Consider candidates in ascending order of per-coordinate mean squared error (MSE) on training points. Accept the first admissible candidate and repeat until none remain. We also ran a separate random-order comparison.
- Compare three rules. The link rule enforces the ordinary link condition. The forest rule checks the component graphs for cycles. The pairwise control requires only that the two proposed regions intersect in exactly one component. This last rule is a simplified control.
- Use seeds 0–19 for every rule, ordering, and space, giving 360 paths and 7,095 states. Each seed uses the same mesh for its space, so the 20 seeds do not represent 20 independently sampled manifolds.
- Build multinerve boundary matrices from face maps and compute ranks over F₂. The target (β₀, β₁, β₂) values are (1, 1, 0) for the circle, (1, 0, 1) for the sphere, and (1, 2, 1) for the torus.
- For an independent check of each intersection, choose one original vertex from each participating chart. Retain tuples whose vertices lie on a common face. The open stars of these tuples cover the intersection. Every intersection in this finer cover is empty or the open star of a simplex, so its nerve homology reveals the components and holes in the actual intersection.
- On a pentagon and the boundaries of a tetrahedron and an octahedron, enumerate every reachable partition for each of the two topological rules. Direct inspection of the original shapes yielded zero disagreements across 1,068 proposed next merges. The complexes in these intersection checks are graphs or subcomplexes of surfaces. A proper subcomplex of a connected closed triangulated surface collapses to a graph. In general, vanishing positive Betti numbers do not imply contractibility.

### Chart counts and topology

The table reports terminal states under PCA ordering, as means or match counts over 20 seeds. Multinerve edges count transitions when we store a separate transition per component for each chart pair. A single pair may have multiple edges.

| Space | Rule | Mean charts | Mean edges | Multinerve matches | Ordinary nerve matches |
|---|---|---:|---:|---:|---:|
| Circle | Link | 3 | 3 | 20/20 | 20/20 |
| Circle | Forest | 2 | 2 | 20/20 | 0/20 |
| Circle | Pairwise | 2 | 2 | 20/20 | 0/20 |
| Sphere | Link | 4 | 6 | 20/20 | 20/20 |
| Sphere | Forest | 3 | 3 | 20/20 | 0/20 |
| Sphere | Pairwise | 1 | 0 | 0/20 | 0/20 |
| Torus | Link | 8.35 | 25.05 | 20/20 | 20/20 |
| Torus | Forest | 3.25 | 9.75 | 20/20 | 0/20 |
| Torus | Pairwise | 3.25 | 9.75 | 20/20 | 0/20 |

Ignoring component multiplicities at the forest rule’s terminal state lost the correct Betti numbers in every trial. With random ordering on the torus, the mean terminal counts were 8.10 for the link rule and 3.15 for the forest rule. The two rules impose different requirements on the cover. Downstream methods using the ordinary nerve cannot directly substitute the componentwise results.

### Why did the pairwise and forest rules agree on the torus?

The argument here assumes a triangulation of a connected closed surface and a sequence of merges preserving the componentwise condition. Initially every edge belongs to exactly two triangles. Merging across a single-component overlap removes the two triangles incident to its edge. Neighboring edges coalesce into one edge for each tree in G({k}). For a tree with r vertices, the old edges have 2r face incidences. The merge removes 2(r−1) of them and leaves two. Thus every edge continues to belong to two triangles by induction.

Since only two triangles meet the candidate edge, a cycle can arise only from a pair of parallel edges. That would mean the two triangles share all three boundary edges. Their sum and the sum of all triangles are both 2-cycles over F₂. Since β₂ = 1 and there are no 3-cells, these two nonzero cycles coincide. The two triangles must therefore be the only triangles. Connectivity then gives a sphere with three vertices and three edges. This cannot occur on the torus.

**Implication.** This torus experiment gives no basis for claiming that the forest rule outperforms the pairwise rule. Covers with higher-order intersections and examples in three dimensions are better suited to distinguishing them. The argument depends on the specified initial cover and merge operation.

## 5. Reconstruction error as the chart count falls

We selected several covers along the PCA-ordered paths and trained a small autoencoder independently on each chart. The fully connected network had dimensions D → 16 → d → 16 → D, with tanh hidden layers and linear latent and output layers. D is the input dimension. We used d = 1 on the circle and d = 2 on surfaces. We subtracted each chart’s training mean, then used Adam for 800 updates with batches of 64. The learning rate was 0.005 for the first 640 updates and 0.001 thereafter. Initial weights were matched within each seed and space.

For each evaluation point, we averaged per-coordinate MSE over all charts containing that point, then averaged over points. This measures local reconstruction error with known memberships. Gate selection and the accuracy of learned transitions were outside this evaluation. Values are means ± sample standard deviations over 20 seeds.

| Space | Rule and stopping point | Mean charts | Evaluation MSE |
|---|---|---:|---:|
| Circle | Link endpoint | 3 | 0.00117 ± 0.00053 |
| Circle | Forest endpoint | 2 | 0.00249 ± 0.00115 |
| Sphere | Link endpoint | 4 | 0.00409 ± 0.00216 |
| Sphere | Forest endpoint | 3 | 0.00638 ± 0.00403 |
| Torus | Link at 9 charts | 9 | 0.00524 ± 0.00234 |
| Torus | Forest at 9 charts | 9 | 0.00518 ± 0.00184 |
| Torus | Link endpoint | 8.35 | 0.00700 ± 0.00394 |
| Torus | Forest at each seed’s terminal link count | 8.35 | 0.00610 ± 0.00267 |
| Torus | Forest at 6 charts | 6 | 0.01371 ± 0.00473 |
| Torus | Forest endpoint | 3.25 | 0.05425 ± 0.01914 |

**Matched counts.** With nine torus charts, the mean paired difference in MSE (forest minus link) was −0.000061. An illustrative 95% paired t interval was [−0.000584, 0.000462], giving little evidence of an improvement. Error fell for 5 seeds, tied for 11, and rose for 4. This exploratory comparison had no multiple-testing correction. At nine charts under the forest rule, the ordinary nerve matched the target Betti numbers in 11 trials and the multinerve matched in all 20.

**At termination.** The ratio of mean MSEs on the torus was 0.05425 / 0.00700 ≈ 7.75. Error increased in all 20 seeds. Fixing each chart’s network architecture allowed the total parameter count to vary. Chart count and model capacity remain confounded.

## 6. When to defer a decision with finite samples

### 6.1. The risk of treating unobserved intersections as empty

On the tetrahedral boundary, suppose each sample independently falls in the interior of face 012, 013, 023, or 123. Assign probability p to the last face and (1−p)/3 to each of the others. Each sample reveals only the three chart indices containing it. Build the initial nerve from observed faces and their subfaces.

Count it as a failure if the rule allows the merge of 2 and 3 after merging 0 and 1. Defer when missing faces prevent the merges from even becoming candidates. There are 16 possible sets of observed faces, so updating state probabilities one sample at a time gives the exact failure probability without simulation. Given that both candidates exist, only observing all four faces lets the rule reject the second merge in this example. Missing a face either removes one of the parallel edges or separates their endpoints.

| Probability of face 123 | 20 points | 100 points | 300 points |
|---|---:|---:|---:|
| 25% | 1.268% | Below 0.001% | Below 0.001% |
| 5% | 35.953% | 0.592% | Below 0.001% |
| 1% | 81.792% | 36.603% | 4.904% |

The table gives the unconditional probability of accepting the unsafe merge. More generally, suppose the initial cover is known to be an ordinary good cover, memberships are exact, and each of F maximal simplices has probability at least p<sub>min</sub> of being observed per draw. A union bound gives probability at most F exp(−n p<sub>min</sub>) of missing any maximal simplex in n independent draws. For F = 4 and p<sub>min</sub> = 0.01, 439 samples bring the bound below 5%. Given the correct initial nerve, Proposition 2 tracks subsequent exact unions.

### 6.2. A small experiment with noisy labels

Compare the sphere with the closed disk obtained by removing the interior of face 123. The correct second decision is rejection on the sphere and acceptance on the disk. Both initial covers are ordinary good covers. Set p to 1% for the sphere and 0% for the disk. Independently replace each observed label with a uniformly drawn label from the four faces with probability η = 2%. A replacement can draw the original label again.

An absent face has observed count distributed as Bin(n, 0.005). A present face has count Bin(n, q) with q ≥ 0.0148. Using both binomial tails, we limited each of the two possible errors, declaring an absent face present or a present face absent, to probability at most 0.05/4. Defer the merge decision if any face remains unresolved. At n = 1,000, for example, classify counts up to 6 as absent, counts of 12 or more as present, and counts from 7 through 11 as unresolved.

For any given face only one true state applies. Summing over four faces bounds the probability of making any definite misclassification by 5%. **The denominator includes deferred trials.** The conditional error rate among answered trials may differ. The bound assumes a sample size fixed in advance and does not cover repeated tests at arbitrarily chosen stopping times.

| Samples | Space | Error with one observation sufficient for presence | Error with deferral | Deferred |
|---|---|---:|---:|---:|
| 100 | Sphere | 22.630% | 0.000% | 93.934% |
| 100 | Disk | 39.248% | 0.210% | 99.790% |
| 1,000 | Sphere | 0.000% | 0.854% | 18.662% |
| 1,000 | Disk | 99.368% | 0.472% | 23.128% |
| 2,000 | Sphere | 0.000% | 0.828% | 0.660% |
| 2,000 | Disk | 99.988% | 0.750% | 0.700% |

We simulated 50,000 trials per setting. A value of 0.000% means we observed no errors in those trials. An error is an unsafe acceptance on the sphere or an unnecessary rejection on the disk. With small samples, deferral reduced errors but left almost every trial undecided.

**Limitations.** The list of possible faces, maximum intersection order, minimum probability, and noise model are known here. The analysis excludes measurement noise in continuous coordinates and gates that change during training. It cannot certify contractibility from arbitrary point clouds.

## 7. Related work and proposed experiments

| Related work | What it addresses | What we want to compare |
|---|---|---|
| [Schonsheck et al., Chart Auto-Encoders](https://arxiv.org/pdf/1912.10094) | Initializing many charts and pruning unused ones | The effect of checking higher-order intersections after pruning |
| [Cohn et al., Topologically-Informed Atlas Learning](https://arxiv.org/pdf/2110.00429) | Pairwise intersection connectivity and checks for long atomic cycles | Failures involving simultaneous overlaps with other regions |
| [Scoccola, Lim, and Harrington, ICML 2025](https://proceedings.mlr.press/v267/scoccola25a.html) | Cover optimization and homology recovery with ShapeDiscover | Compression that retains inclusions between intersection components |
| [Paluzo-Hidalgo and Ike, 2026](https://arxiv.org/html/2602.22873v2) | Chartwise learning and componentwise orientation information | How to validate transition maps after changing a cover |

The link condition, multinerve, and binomial tests are established tools. We treat Propositions 1 and 2 as implementation-oriented corollaries. The papers reviewed here did not identify an identical experiment combining this merge test with local AE error constraints. Priority remains an open question.

### Hypothesis for the next stage

**Can retaining intersection components reduce the number of charts needed at the same reconstruction error limit?** Error changed sharply between nine and six torus charts. Start around seven to nine charts and study the sphere and disk misclassifications separately.

1. **Separate the data.** Use fresh meshes and unused seeds. Keep training, stopping decisions, and final evaluation independent. The present evaluation values informed exploration, so reserve fresh data for the next validation.
2. **Set the tolerance in advance.** For each seed, try a budget of 1.10 times the validation MSE at the link rule’s endpoint. This multiplier is a proposal for the next experiment. Prespecify 1.00 and 1.25 as comparisons.
3. **Implement merging and rollback.** Retrain local AEs only for topologically admissible candidates. Monitor the worst 5% of errors in each region and the smallest singular value of the Jacobian restricted to the tangent space, alongside mean error. Restore the entire previous cover when a proposal exceeds budget. Arbitrary repartitioning requires separate validation.
4. **Match conditions.** Compare fixed chart counts, the link rule, the forest rule, and the pairwise control with a shared initial cover, model, and training budget. Add a control with matched total parameters. The primary outcome is chart count within budget. Secondary outcomes are the intersection defect rate, deferral rate, number of component-specific transitions, and runtime.
5. **Specify failure criteria.** Withhold claims of compression benefits if the chart count fails to fall on fresh data, if errors exceed budget, or if component bookkeeping offsets the savings. In that case, identify when the ordinary nerve fails.

### Reproduction data

Stage 01 includes full merge histories, per-seed reconstruction errors, exact finite-sample calculations, label-noise experiments, and seven tests. We used Python 3.9.13 and NumPy 1.24.2 on CPU. This stage excludes direct performance comparisons with published CAE implementations or ShapeDiscover, real-data evaluation, and dynamic splitting during training.
