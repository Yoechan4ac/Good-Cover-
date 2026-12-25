"""Fit local MLPs after the combinatorial merges. Requires experiment.py output."""
import argparse
import csv
from pathlib import Path
import numpy as np
from experiment import TARGET, sample, vertex_masks, facet_ids, write_csv


def init(size, d, rng):
    widths = (size, 16, d, 16, size)
    params = []
    for a, b in zip(widths, widths[1:]):
        params.extend([rng.normal(size=(a, b))*np.sqrt(2/(a+b)), np.zeros(b)])
    return params


def model(x, params, backprop=False):
    w1, b1, w2, b2, w3, b3, w4, b4 = params
    a = np.tanh(x @ w1 + b1)
    z = a @ w2 + b2
    b = np.tanh(z @ w3 + b3)
    err = b @ w4 + b4 - x
    if not backprop:
        return err
    g = 2*err/err.size
    gb = (g @ w4.T) * (1-b*b)
    gz = gb @ w3.T
    ga = (gz @ w2.T) * (1-a*a)
    return [x.T @ ga, ga.sum(0), a.T @ gz, gz.sum(0),
            z.T @ gb, gb.sum(0), b.T @ g, g.sum(0)]


def train_chart(train, test, d, seed, steps):
    rng = np.random.default_rng(70000 + seed)
    x = train.reshape(-1, train.shape[-1])
    mu = x.mean(0)
    x = x - mu
    params = init(x.shape[1], d, rng)
    m, v = [[np.zeros_like(p) for p in params] for _ in range(2)]
    batches = rng.integers(len(x), size=(steps, 64))
    for t, ix in enumerate(batches, 1):
        grads = model(x[ix], params, True)
        lr = 0.005 if t <= 0.8*steps else 0.001
        for i, (p, g) in enumerate(zip(params, grads)):
            m[i] = 0.9*m[i] + 0.1*g
            v[i] = 0.999*v[i] + 0.001*g*g
            p -= lr*(m[i]/(1-0.9**t))/(np.sqrt(v[i]/(1-0.999**t)) + 1e-8)
    err = model(test-mu, params)
    return (err*err).mean((1, 2))


def fit_path(name, seed, rows, steps):
    faces, dim, train, test = sample(name, seed)
    stars = vertex_masks(faces)
    by_rule = {rule: {int(r['charts']): r for r in rows if r['rule'] == rule}
               for rule in ('link', 'forest')}
    k = min(by_rule['link'])
    regimes = [('link_stop', 'link', k), ('forest_at_link_k', 'forest', k),
               ('forest_stop', 'forest', min(by_rule['forest']))]
    if name == 'torus':
        regimes.extend([('link_k9', 'link', 9), ('forest_k9', 'forest', 9),
                        ('forest_k6', 'forest', 6)])
    cache = {}
    for tag, rule, n in regimes:
        row = by_rule[rule][n]
        charts = {}
        for v, c in enumerate(map(int, row['colors'].split())):
            charts[c] = charts.get(c, 0) | stars[v]
        assert len(charts) == n
        costs, counts = np.zeros(len(faces)), np.zeros(len(faces))
        for mask in charts.values():
            ix = facet_ids(mask)
            if mask not in cache:
                cache[mask] = train_chart(train[ix], test[ix], dim, seed, steps)
            costs[ix] += cache[mask]
            counts[ix] += 1
        yield dict(space=name, seed=seed, regime=tag, charts=n, iterations=steps,
                   multinerve_ok=row['multinerve_ok'], plain_ok=row['plain_ok'],
                   pca_test_mse=row['pca_test_mse'], ae_test_mse=float(np.mean(costs/counts)))


def run(folder, steps):
    with (folder/'steps.csv').open(encoding='utf-8') as f:
        data = [r for r in csv.DictReader(f) if r['order'] == 'pca']
    seeds = sorted({int(r['seed']) for r in data})
    output = []
    for name in TARGET:
        for seed in seeds:
            subset = [r for r in data if r['space'] == name and int(r['seed']) == seed]
            output.extend(fit_path(name, seed, subset, steps))
        for tag in sorted({r['regime'] for r in output if r['space'] == name}):
            values = [r['ae_test_mse'] for r in output if r['space'] == name and r['regime'] == tag]
            print(name, tag, len(values), np.mean(values), np.std(values, ddof=1)
                  if len(values) > 1 else None, flush=True)
    write_csv(folder/'ae.csv', output)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--out', type=Path, default=Path('rerun'))
    cli.add_argument('--steps', type=int, default=800)
    args = cli.parse_args()
    run(args.out, args.steps)
