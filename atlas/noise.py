"""A selective merge decision under a known label noise model.

Four candidate triples, no other maximal faces. A draw's true triple
is replaced with a uniform random triple with known probability eta.
Every nonzero face mass is assumed at least pmin. All are assumptions.
"""
import argparse
import math
from pathlib import Path
import numpy as np
from experiment import write_csv
from sampling import decision


def binomial(n, q):
    if q == 0:
        return np.r_[1., np.zeros(n)]
    if q == 1:
        return np.r_[np.zeros(n), 1.]
    j = np.arange(n+1)
    logp = np.array([math.lgamma(n+1)-math.lgamma(i+1)-math.lgamma(n-i+1)
                     for i in range(n+1)])
    logp += j*math.log(q) + (n-j)*math.log1p(-q)
    p = np.exp(logp - logp.max())
    return p/p.sum()


def bounds(n, eta, pmin, alpha):
    """Return maximum count classified absent, minimum classified present."""
    q0 = eta/4
    q1 = q0 + (1-eta)*pmin
    hi = binomial(n, q0)[::-1].cumsum()[::-1]
    lo = binomial(n, q1).cumsum()
    k = int(np.append(np.flatnonzero(hi <= alpha/4), n+1)[0])
    ell = int(np.append(-1, np.flatnonzero(lo <= alpha/4))[-1])
    if k <= ell+1:  # Feasible to decide always. Balance the two tails.
        k = max(k, min(ell+1, math.ceil(n*(q0+q1)/2)))
        ell = k-1
    return ell, k


def labels(counts, ell, k):
    """Output 1 for permit, -1 for deny and 0 for abstention."""
    certain = ((counts >= k) | (counts <= ell)).all(axis=1)
    mask = (counts >= k) @ np.array([1, 2, 4, 8])
    lookup = np.array([{'unsafe_accept': 1, 'reject': -1, 'skip': 0}[decision(i)]
                       for i in range(16)])
    return np.where(certain, lookup[mask], 0)


def run(folder, reps=50000, eta=0.02, pmin=0.01, alpha=0.05):
    rng = np.random.default_rng(2026)
    output = []
    for n in (100, 500, 1000, 2000, 5000, 10000):
        ell, k = bounds(n, eta, pmin, alpha)
        for name, p, correct in [('sphere', pmin, -1), ('disk', 0., 1)]:
            probs = np.array([(1-p)/3]*3 + [p])
            counts = rng.multinomial(n, (1-eta)*probs + eta/4, size=reps)
            for rule, low, high in [('one_hit', 0, 1), ('selective', ell, k)]:
                y = labels(counts, low, high)
                wrong, abstain = np.mean(y == -correct), np.mean(y == 0)
                output.append(dict(n=n, space=name, rule=rule, eta=eta, p_min=pmin,
                                   alpha=alpha, trials=reps, absent_max=low, present_min=high,
                                   correct=np.mean(y == correct), wrong=wrong, abstain=abstain))
                print(n, name, rule, low, high, 'wrong', wrong, 'abstain', abstain)
    folder.mkdir(exist_ok=True, parents=True)
    write_csv(folder/'noise.csv', output)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--out', type=Path, default=Path('rerun'))
    run(cli.parse_args().out)
