# Merging charts while tracking intersection components

[日本語](README.md) · **English** · [Project overview](../README.en.md)

The [research note](research.en.md) gives the criteria, proofs, counterexamples, and preliminary results. Download the [standalone HTML edition](research.en.html) for offline reading.

## Reproduce the experiments

We tested with Python 3.9.13 and NumPy 1.24.2 on CPU. The experiments require no GPU, external data, or pretrained models. Run these commands in this directory with NumPy installed.

~~~sh
python -B test_atlas.py
python -B experiment.py
python -B autoencoder.py
python -B sampling.py
python -B noise.py
python -B summarize.py
~~~

New runs write to `rerun` by default. The recorded measurements are in `results`. Run `experiment.py` before `autoencoder.py` because the latter reads `steps.csv`. For a quick check use `python -B experiment.py --seeds 1` followed by `python -B autoencoder.py --steps 30`. Avoid interval estimates from a small number of seeds. CPU and linear algebra libraries may affect rounding and the order of tied candidates. Keep Python assertions enabled.

## Code and records

- [nerve.py](nerve.py) uses only the standard library. `cells[S][p][i]` identifies the component of the intersection indexed by S without i that contains component p of the intersection indexed by S. Component IDs are local to each index set. `merge` returns a new dictionary and shares existing boundary dictionaries, which should remain read-only. For controlled counterexamples, `merge` permits unsafe operations. Call `allowed` first in normal use.
- In [steps.csv](results/steps.csv), each row describes a state just before a merge or at termination. Identify a path by `space`, `seed`, `rule`, and `order`. The rules are `link` for the ordinary link condition, `forest` for cycle detection, and `pair` for the two-region control. `order` specifies candidate order. `terminal=1` marks the stopping state, `colors` maps original vertices to current charts, and `next_merge` lists the retained label followed by the absorbed label, separated by a hyphen.
- `edges` and `triangles` count edges and faces with component multiplicities. `b0` through `b2` give multinerve Betti numbers. `plain_b0` through `plain_b2` give ordinary nerve values. Flags ending in `ok` mark agreement with the target Betti numbers. `overlap_holes` sums β₁ + β₂ over all nonempty intersections, including individual regions, as independently checked on the original mesh.
- [summary.csv](results/summary.csv) aggregates terminal states. `ok_multinerve`, `ok_plain`, and `defect_runs` are trial counts. [ae.csv](results/ae.csv) records local autoencoders trained separately at selected states along PCA-ordered paths. `link_stop` and `forest_stop` mark each rule’s endpoint. `forest_at_link_k` uses the link rule’s terminal count for the same seed. Suffixes `k9` and `k6` indicate fixed chart counts.
- `sampling.py` enumerates observation states for four faces and writes [sampling.csv](results/sampling.csv). `unsafe_accept` is the unconditional probability of admitting the unsafe merge. `risk_given_candidate` conditions on both proposed merges being candidates.
- `noise.py` simulates label replacement and writes [noise.csv](results/noise.csv). `wrong` uses all trials as its denominator and counts unsafe acceptance on the sphere or unnecessary rejection on the disk. `abstain` is the fraction deferred.
- Run `python -B summarize.py --out results` to summarize the supplied data. The script reports illustrative intervals using a t quantile with 19 degrees of freedom only for runs with 20 seeds.

## Minimal example with four charts reduced to three

~~~python
from itertools import combinations
from nerve import ordinary, allowed, merge, betti
k = ordinary(combinations(range(4), 3))
assert not allowed(k, 0, 1, "link")
assert allowed(k, 0, 1, "forest")
h = merge(k, 0, 1)
assert betti(h) == (1, 0, 1)
assert betti(ordinary(h)) == (1, 0, 0)
assert not allowed(h, 2, 3, "forest")
~~~

Starting from an ordinary nerve requires an initial cover known to be a good cover in the ordinary sense. If some initial intersections are already disconnected, supply component records and face maps. A finite collection of observed points alone does not establish an open cover of the underlying space.
