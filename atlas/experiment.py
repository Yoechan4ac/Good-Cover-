"""Reproducible CPU pilot on open vertex stars, with known incidence."""
import argparse
import csv
import itertools
from pathlib import Path
from statistics import mean
import numpy as np
from nerve import (allowed, betti, count_cells, geometry_check, indices,
                   merge, ordinary, validate)

TARGET = {'circle': (1, 1, 0), 'sphere': (1, 0, 1), 'torus': (1, 2, 1)}


def mesh(name):
    if name == 'circle':
        n = 12
        t = np.arange(n)*2*np.pi/n
        return np.stack([np.cos(t), np.sin(t)], axis=1), [(i, (i+1) % n) for i in range(n)]
    if name == 'sphere':
        # Subdivide each face of an octahedron into four, project vertices.
        xyz = list(np.vstack((np.eye(3), -np.eye(3))))
        mids, faces = {}, []
        def midpoint(i, j):
            key = tuple(sorted((i, j)))
            if key not in mids:
                mids[key] = len(xyz)
                xyz.append((xyz[i]+xyz[j])/np.sqrt(2))
            return mids[key]
        for a, b, c in itertools.product((0, 3), (1, 4), (2, 5)):
            u, v, w = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            faces.extend([(a, u, w), (b, v, u), (c, w, v), (u, v, w)])
        return np.array(xyz), faces
    if name == 'torus':
        n = 6
        t = np.arange(n)*2*np.pi/n
        xy = np.stack([np.cos(t), np.sin(t)], axis=1)
        xyz = [np.r_[x, y] for x in xy for y in xy]
        def vertex(i, j):
            return (i % n)*n + j % n
        faces = []
        for i, j in itertools.product(range(n), repeat=2):
            a, b = vertex(i, j), vertex(i+1, j)
            c, d = vertex(i+1, j+1), vertex(i, j+1)
            faces.extend([(a, b, c), (a, c, d)])
        return np.array(xyz), faces
    raise ValueError(name)


def sample(name, seed):
    pts, faces = mesh(name)
    rng = np.random.default_rng(seed)
    vectors = pts[np.asarray(faces)]
    dim = len(faces[0])-1
    def draw(n):
        weights = rng.dirichlet(np.ones(dim+1), (len(faces), n))
        x = weights @ vectors
        y = x.reshape(-1, 2) if name == 'torus' else x.reshape(-1, x.shape[-1])
        y /= np.linalg.norm(y, axis=1, keepdims=True)
        return y.reshape(x.shape)
    return faces, dim, draw(32), draw(64)


def vertex_masks(faces):
    masks = {}
    for j, face in enumerate(faces):
        for v in face:
            masks[v] = masks.get(v, 0) | (1 << j)
    return masks


def facet_ids(mask):
    return [j for j in range(mask.bit_length()) if (mask >> j) & 1]


def pca_functions(train, test, dim):
    # Aggregate sufficient statistics per facet, caching each union only once.
    sums, grams = train.sum(1), train.transpose(0, 2, 1) @ train
    cache, errors = {}, {}
    def fit(mask):
        if mask not in cache:
            ix = facet_ids(mask)
            count = len(ix)*train.shape[1]
            mu = sums[ix].sum(0)/count
            cov = grams[ix].sum(0)/count - np.outer(mu, mu)
            eig, vec = np.linalg.eigh(cov)
            cache[mask] = (float(eig[:-dim].sum()/train.shape[-1]), mu, vec[:, -dim:])
        return cache[mask]
    def test_mse(masks):
        # Mean over active charts per point; uniform weight per facet.
        costs, n = np.zeros(len(test)), np.zeros(len(test))
        for mask in masks.values():
            ix = facet_ids(mask)
            if mask not in errors:
                _, mu, w = fit(mask)
                z = test[ix] - mu
                errors[mask] = ((z - (z @ w) @ w.T)**2).mean((1, 2))
            costs[ix] += errors[mask]
            n[ix] += 1
        assert (n > 0).all()
        return float(np.mean(costs/n))
    return fit, test_mse


def audit(cells, faces, labels, rule):
    data = geometry_check(faces, labels)
    assert {s: len(f) for s, f in cells.items()} == {s: h[0] for s, h in data.items()}
    defects = sum(h[1] + h[2] for h in data.values())
    if rule != 'pair':
        assert defects == 0
    if rule == 'link':
        assert all(h[0] == 1 for h in data.values())
    return defects


def trajectory(name, seed, rule, order, faces, fit, test_mse):
    masks = vertex_masks(faces)
    labels = list(range(len(masks)))
    cells = ordinary(faces)
    rng = np.random.default_rng(seed + 20000)
    rows = []
    while True:
        validate(cells)
        counts = count_cells(cells)
        h = betti(cells)
        plain = betti(ordinary(cells))
        if rule != 'pair':
            assert h == TARGET[name]
        edges = indices(cells, 2)
        if order == 'pca':
            edges.sort(key=lambda e: fit(masks[e[0]] | masks[e[1]])[0])
        elif order == 'random':
            rng.shuffle(edges)
        choice = next(((a, b) for a, b in edges if allowed(cells, a, b, rule)), None)
        # Independent direct homology of all intersections at each step.
        defects = audit(cells, faces, labels, rule)
        rows.append(dict(space=name, seed=seed, rule=rule, order=order, charts=counts[0],
                         edges=counts[1], triangles=counts[2], b0=h[0], b1=h[1], b2=h[2],
                         multinerve_ok=int(h == TARGET[name]), plain_ok=int(plain == TARGET[name]),
                         plain_b0=plain[0], plain_b1=plain[1], plain_b2=plain[2],
                         overlap_holes=defects, pca_test_mse=test_mse(masks),
                         terminal=int(choice is None), next_merge='-'.join(map(str, choice or ())),
                         colors=' '.join(map(str, labels))))
        if choice is None:
            return rows
        a, b = choice
        cells = merge(cells, a, b)
        masks[a] |= masks.pop(b)
        labels = [a if x == b else x for x in labels]


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(seeds, folder):
    folder.mkdir(exist_ok=True, parents=True)
    steps, summary = [], []
    for name in TARGET:
        for seed in range(seeds):
            faces, dim, train, test = sample(name, seed)
            fit, test_mse = pca_functions(train, test, dim)
            for order in ('pca', 'random'):
                for rule in ('link', 'forest', 'pair'):
                    steps.extend(trajectory(name, seed, rule, order, faces, fit, test_mse))
        for order in ('pca', 'random'):
            for rule in ('link', 'forest', 'pair'):
                t = [x for x in steps if (x['space'], x['rule'], x['order']) == (name, rule, order)
                     and x['terminal']]
                ks = [x['charts'] for x in t]
                summary.append(dict(space=name, order=order, rule=rule, seeds=seeds,
                                    mean_charts=mean(ks), min_charts=min(ks), max_charts=max(ks),
                                    mean_edges=mean(x['edges'] for x in t),
                                    mean_triangles=mean(x['triangles'] for x in t),
                                    ok_multinerve=sum(x['multinerve_ok'] for x in t),
                                    ok_plain=sum(x['plain_ok'] for x in t),
                                    defect_runs=sum(x['overlap_holes'] > 0 for x in t),
                                    mean_pca_mse=mean(x['pca_test_mse'] for x in t)))
                print(summary[-1], flush=True)
    write_csv(folder/'steps.csv', steps)
    write_csv(folder/'summary.csv', summary)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--seeds', type=int, default=20)
    cli.add_argument('--out', type=Path, default=Path('rerun'))
    args = cli.parse_args()
    run(args.seeds, args.out)
