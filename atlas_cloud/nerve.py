"""Component-level nerve with face maps. Only the Python standard library is needed.

cells[S][p][i] is the id of the component containing p after dropping chart i.
Component ids are local to S. A vertex has an empty boundary dictionary.
"""
from collections import defaultdict
from itertools import combinations


def subsets(vertices):
    vertices = sorted(vertices)
    for k in range(1, len(vertices) + 1):
        for face in combinations(vertices, k):
            yield frozenset(face)


def ordinary(faces):
    return {s: {0: {i: 0 for i in s} if len(s) > 1 else {}}
            for face in faces for s in subsets(face)}


def indices(cells, k):
    return sorted(tuple(sorted(s)) for s in cells if len(s) == k)


def rank_mod2(columns):
    pivots = {}
    for x in columns:
        while x:
            i = x.bit_length() - 1
            if i not in pivots:
                pivots[i] = x
                break
            x ^= pivots[i]
    return len(pivots)


def betti(cells):
    """Cellular homology of the simplicial poset over F_2. Pad through degree 2."""
    size = max(3, max(map(len, cells), default=0))
    basis = [{(s, p): j for j, (s, p) in enumerate(
              (s, p) for s, ids in cells.items() if len(s) == k for p in ids)}
             for k in range(1, size + 1)]
    ranks = [0]
    for k in range(1, size):
        ranks.append(rank_mod2(
            sum(1 << basis[k-1][s - {i}, q] for i, q in cells[s][p].items())
            for s, p in basis[k]))
    ranks.append(0)
    return tuple(len(basis[k]) - ranks[k] - ranks[k+1] for k in range(size))


def validate(cells):
    for s, ids in cells.items():
        assert s and ids
        for boundary in ids.values():
            assert set(boundary) == (s if len(s) > 1 else set())
            for i, q in boundary.items():
                assert q in cells[s - {i}]
                if len(s) >= 3:
                    for j in s - {i}:
                        assert (cells[s - {i}][q][j] ==
                                cells[s - {j}][boundary[j]][i])


class DSU:
    """Union-find. A parallel edge counts as a cycle."""
    def __init__(self, keys):
        self.parent = {k: k for k in keys}

    def root(self, k):
        while self.parent[k] != k:
            self.parent[k] = self.parent[self.parent[k]]
            k = self.parent[k]
        return k

    def join(self, x, y):
        x, y = self.root(x), self.root(y)
        if x == y:
            return False
        self.parent[y] = x
        return True


def link_ok(cells, a, b):
    """For use only if each nonempty intersection is already contractible."""
    return all((s | {b}) in cells for s in cells if a in s and b not in s
               and (s - {a}) | {b} in cells)


def forest_ok(cells, a, b):
    """For use with contractible charts and componentwise contractible overlaps."""
    if len(cells.get(frozenset((a, b)), {})) != 1:
        return False
    for s, edges in cells.items():
        if a not in s or b not in s or len(edges) < 2:
            continue  # A bipartite graph with fewer than two edges is a forest.
        d = DSU((i, p) for i in (a, b) for p in cells[s - ({a, b} - {i})])
        for f in edges.values():
            if not d.join((a, f[b]), (b, f[a])):
                return False
    return True


def allowed(cells, a, b, rule):
    if rule == 'link':
        return link_ok(cells, a, b)
    if rule == 'forest':
        return forest_ok(cells, a, b)
    if rule == 'pair':
        return len(cells.get(frozenset((a, b)), {})) == 1
    raise ValueError(rule)


def merge(cells, a, b):
    """Return component data after exact set union, keeping label a.

    Works on pi_0 even after an unsafe merge. The multinerve then need
    not recover the space. Caller is responsible for checking the rule.
    """
    assert a != b and frozenset((a, b)) in cells
    ab = {a, b}
    out = {s: ids for s, ids in cells.items() if not s & ab}
    rests = {s - ab for s in cells if s & ab}
    remap = {}
    for t in sorted(rests, key=lambda s: (len(s), sorted(s))):
        v = t | {a}
        keys = [(i, p) for i in (a, b) for p in cells.get(t | {i}, {})]
        d = DSU(keys)
        for f in cells.get(t | ab, {}).values():
            d.join((a, f[b]), (b, f[a]))
        ids = out[v] = {}
        labels = {}
        for i, p in keys:
            q = labels.setdefault(d.root((i, p)), len(labels))
            remap[t, i, p] = q
            f = cells[t | {i}][p]
            boundary = {j: remap[t - {j}, i, f[j]] for j in t}
            if t:
                boundary[a] = f[i]
            if q in ids:
                assert ids[q] == boundary
            ids[q] = boundary
    return out


def count_cells(cells):
    return tuple(sum(len(ids) for s, ids in cells.items() if len(s) == k)
                 for k in range(1, 4))


def geometry_check(facets, colors):
    """Independent check for the experiment's 1D/2D triangulations.

    For each index set choose one original vertex of each color in a
    common face. All such transversals per facet span a simplex in a
    secondary nerve. Its homology is the actual overlap homology.
    """
    from itertools import product
    nerves = defaultdict(list)
    for face in facets:
        by_color = defaultdict(list)
        for v in face:
            by_color[colors[v]].append(v)
        for s in subsets(by_color):
            nerves[s].append(list(product(*(by_color[c] for c in sorted(s)))))
    return {s: betti(ordinary(f)) for s, f in nerves.items()}
