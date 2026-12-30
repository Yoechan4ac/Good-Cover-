"""Topology proposals are pure functions. Only validated states may be committed."""
from collections import deque
from dataclasses import dataclass
import numpy as np
if __package__:
    from .nerve import ordinary, merge, allowed, indices, geometry_check, validate, betti
else:
    from nerve import ordinary, merge, allowed, indices, geometry_check, validate, betti


def canonical(blocks):
    return tuple(sorted(tuple(sorted(b)) for b in blocks))


@dataclass(frozen=True)
class Cover:
    groups: tuple
    cells: dict

    @property
    def k(self):
        return len(self.groups)


class Topology:
    def __init__(self, mesh, train):
        self.mesh = mesh
        self.n = len(mesh.vertices)
        self.start = Cover(tuple((i,) for i in range(self.n)), ordinary(mesh.faces))
        # Always compare against the inferred nerve, never a labelled target.
        self.initial_betti = self.homology(self.start.cells)
        self.empirical = hasattr(train, "active")
        self.vertex_facets = [set() for _ in range(self.n)]
        self.adj = [set() for _ in range(self.n)]
        for i, face in enumerate(mesh.faces):
            for v in face:
                self.vertex_facets[v].add(i)
                self.adj[v].update(set(face)-{v})
        if self.empirical:
            # A row of training data is an observed point, not a maximal simplex.
            self.vertex_facets = [set(np.flatnonzero(train.active[:, v]).tolist())
                                  for v in range(self.n)]
        x = train.x if isinstance(train.x, np.ndarray) else train.x.cpu().numpy()
        self.samples = np.asarray(x, dtype=np.float64)
        self.scores = {}
        self.history = {}
        self.audit(self.start)

    @staticmethod
    def homology(cells):
        values = list(betti(cells))
        while len(values) > 3 and values[-1] == 0:
            values.pop()
        return tuple(values)

    def active(self, sample, group):
        if hasattr(sample, "active"):
            return sample.active[:, list(group)].any(axis=1)
        mask = np.zeros(len(self.mesh.faces), dtype=bool)
        mask[self.facets(group)] = True
        return mask

    def facets(self, block):
        return sorted(set.union(*(self.vertex_facets[v] for v in block)))

    def score(self, group):
        if group not in self.scores:
            x = self.samples[self.facets(group)].reshape(-1, self.samples.shape[-1])
            z = x-x.mean(0)
            eig = np.linalg.eigvalsh(z.T @ z / len(z))
            self.scores[group] = float(eig[:-self.mesh.latent].sum()/len(eig))
        return self.scores[group]

    def audit(self, cover):
        """Check independent overlap homology, cell counts, face maps and global Betti."""
        if sorted(v for g in cover.groups for v in g) != list(range(self.n)):
            raise ValueError("bad vertex partition")
        labels = {v: g[0] for g in cover.groups for v in g}
        validate(cover.cells)
        h = self.homology(cover.cells)
        if h != self.initial_betti:
            raise ValueError("multinerve disagrees with the initial nerve")
        if self.empirical:
            # Intersections in the observed subsets must match the quotient nerve.
            # This does not certify continuous-space contractibility.
            expected = ordinary([set(labels[v] for v in face) for face in self.mesh.faces])
            if expected.keys() != cover.cells.keys():
                raise ValueError("empirical nerve projection mismatch")
            return h
        local = geometry_check(self.mesh.faces, labels)
        if {s: len(d) for s, d in cover.cells.items()} != {s: b[0] for s, b in local.items()}:
            raise ValueError("component mismatch")
        if any(any(b[1:]) or (len(s) == 1 and b[0] != 1) for s, b in local.items()):
            raise ValueError("bad overlap or disconnected chart")
        return h

    def options(self, cover, rule="forest"):
        """Return valid merge pairs ordered by training PCA score, and blocked count."""
        by_id = {g[0]: g for g in cover.groups}
        result, blocked = [], 0
        for a, b in indices(cover.cells, 2):
            if not allowed(cover.cells, a, b, rule):
                blocked += 1
                continue
            left, right = by_id[a], by_id[b]
            parent = tuple(sorted(left+right))
            result.append((self.score(parent), parent, left, right))
        return sorted(result), blocked

    def combine(self, cover, left, right, rule="forest"):
        left, right = sorted((left, right))
        if left not in cover.groups or right not in cover.groups or left == right:
            raise ValueError("inactive operands")
        if not allowed(cover.cells, left[0], right[0], rule):
            raise ValueError("forbidden contraction")
        parent = tuple(sorted(left+right))
        groups = canonical([g for g in cover.groups if g not in (left, right)]+[parent])
        return Cover(groups, merge(cover.cells, left[0], right[0]))

    def path(self, rule):
        current = self.start
        path = {current.k: current}
        while True:
            choices, _ = self.options(current, rule)
            if not choices:
                return path
            _, union, left, right = choices[0]
            current = self.combine(current, left, right, rule)
            self.history.setdefault(union, (left, right))
            path[current.k] = current

    def certify(self, groups):
        """Rebuild from individual vertex stars. Greedy replay can conservatively fail."""
        groups = canonical(groups)
        if any(not g for g in groups) or sorted(v for g in groups for v in g) != list(range(self.n)):
            raise ValueError("expected disjoint nonempty groups covering all vertices")
        dst = {v: g[0] for g in groups for v in g}
        cells = self.start.cells
        for _ in range(self.n-len(groups)):
            choice = next(((a, b) for a, b in indices(cells, 2)
                           if dst[a] == dst[b] and allowed(cells, a, b, "forest")), None)
            if choice is None:
                return None
            cells = merge(cells, *choice)
        result = Cover(groups, cells)
        self.audit(result)
        return result

    def cut(self, group, anchor):
        """Two-source graph partition, anchored at a high-error original star."""
        def distances(root):
            queue, dist = deque([root]), {root: 0}
            while queue:
                u = queue.popleft()
                for v in self.adj[u].intersection(group):
                    if v not in dist:
                        dist[v] = dist[u]+1
                        queue.append(v)
            if len(dist) != len(group):
                raise ValueError("unconnected domain")
            return dist
        d = distances(anchor)
        other = max(group, key=lambda v: (d[v], v))
        e = distances(other)
        a = tuple(v for v in group if d[v] <= e[v])
        b = tuple(v for v in group if d[v] > e[v])
        return canonical([a, b])

    def splits(self, cover, errors, width, history):
        # errors[g] averages the held-out local reconstruction loss on each facet.
        blocks = sorted((g for g in cover.groups if len(g) > 1),
                        key=lambda g: (-float(errors[g].sum()), g))
        candidates, seen, blocked = [], set(), 0
        for g in blocks:
            anchor = max(g, key=lambda v: float(errors[g][sorted(self.vertex_facets[v])].mean()))
            cuts = [("hotspot", self.cut(g, anchor))]
            if g in history:
                cuts.append(("tree", history[g]))
            for source, parts in cuts:
                if parts in seen:
                    continue
                seen.add(parts)
                trial = self.certify([h for h in cover.groups if h != g]+list(parts))
                if trial is None:
                    blocked += 1
                    continue
                candidates.append((source, g, trial))
                if len(candidates) >= width:
                    return candidates, blocked
        return candidates, blocked

