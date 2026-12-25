"""Exact finite sample risk of a bad merge on the tetrahedral sphere.

Draw a face per point. Within a face, membership is its three vertices.
State is the 4-bit set of witnessed faces. No Monte Carlo approximation.
"""
import argparse
from itertools import combinations
from pathlib import Path
from nerve import ordinary, forest_ok, merge, indices
from experiment import write_csv


FACES = list(combinations(range(4), 3))  # 012, 013, 023, 123


def decision(mask):
    visible = [s for i, s in enumerate(FACES) if mask & (1 << i)]
    k = ordinary(visible)
    if not forest_ok(k, 0, 1):
        return 'skip'
    h = merge(k, 0, 1)
    if (2, 3) not in indices(h, 2):
        return 'skip'
    if forest_ok(h, 2, 3):
        return 'unsafe_accept'
    return 'reject'


def risk(p, ns):
    # Face 123 is rare. The other three faces share the remaining mass.
    probs = [(1-p)/3]*3 + [p]
    dp = [1.] + [0.]*15
    decisions = [decision(i) for i in range(16)]
    for n in range(1, max(ns)+1):
        new = [0.]*16
        for mask, mass in enumerate(dp):
            for i, weight in enumerate(probs):
                new[mask | (1 << i)] += mass*weight
        dp = new
        if n in ns:
            def prob(label):
                return sum(x for x, d in zip(dp, decisions) if d == label)
            a, b, c = prob('unsafe_accept'), prob('reject'), prob('skip')
            assert abs(a+b+c-1) < 1e-10
            # Both 01 and 23 must be present. Losing 012 or 013 can
            # also split endpoints, destroying the parallel-edge cycle.
            r = (1-p)/3
            complete = sum((-1)**k * (1-sum(subset))**n for k in range(5)
                           for subset in combinations(probs, k))
            exact = 1 - (2*r)**n - (r+p)**n - complete
            assert abs(exact-a) < 1e-10
            yield dict(rare_p=p, sample_size=n, unsafe_accept=a, reject=b,
                       skip=c, risk_given_candidate=a/(a+b), full_nerve=dp[15])


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--out', type=Path, default=Path('rerun'))
    folder = cli.parse_args().out
    folder.mkdir(exist_ok=True, parents=True)
    rows = [r for p in (0.25, 0.05, 0.01) for r in risk(p, [5, 10, 20, 50, 100, 200, 300, 439, 500])]
    write_csv(folder/'sampling.csv', rows)
    for r in rows:
        print(r['rare_p'], r['sample_size'], 'bad accept', round(r['unsafe_accept'], 6),
              'complete', round(r['full_nerve'], 6))
