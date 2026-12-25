"""Independent topology checks, counterexamples, and numerical gradient test."""
import unittest
from itertools import combinations
import numpy as np
from nerve import (ordinary, merge, betti, forest_ok, allowed, link_ok, indices,
                   geometry_check, count_cells, validate)
from autoencoder import model, init
from experiment import mesh, TARGET
from sampling import decision, risk
from noise import bounds, binomial, labels


class TestTopology(unittest.TestCase):
    def test_tetrahedron(self):
        k = ordinary(combinations(range(4), 3))
        self.assertFalse(link_ok(k, 0, 1))
        self.assertTrue(forest_ok(k, 0, 1))
        h = merge(k, 0, 1)
        self.assertEqual(count_cells(h), (3, 3, 2))
        self.assertEqual(betti(h), (1, 0, 1))
        self.assertEqual(betti(ordinary(h)), (1, 0, 0))
        self.assertFalse(forest_ok(h, 2, 3))
        self.assertTrue(allowed(h, 2, 3, 'pair'))

    def test_cone_and_suspension(self):
        for poles in [(4,), (4, 5)]:
            faces = [s + (v,) for s in combinations(range(4), 3) for v in poles]
            k = ordinary(faces)
            self.assertTrue(forest_ok(k, 0, 1))
            h = merge(k, 0, 1)
            self.assertEqual(betti(h), (1, 0, 0, len(poles)-1))
            self.assertFalse(forest_ok(h, 2, 3))
            self.assertTrue(allowed(h, 2, 3, 'pair'))
            q = merge(h, 2, 3)
            validate(q)
            self.assertEqual(betti(q), (1, 0, 0))
            true = geometry_check(faces, [0, 0, 2, 2, 4, 5])
            self.assertEqual(true[frozenset((0, 2))], (1, 1, 0))

    def test_four_way_obstruction(self):
        k = ordinary(combinations(range(5), 4))
        h = merge(k, 0, 1)
        self.assertTrue(all(len(ids) == 1 for s, ids in h.items() if len(s) <= 3))
        self.assertEqual(len(h[frozenset((0, 2, 3, 4))]), 2)
        self.assertFalse(forest_ok(h, 2, 3))
        self.assertEqual(betti(h), (1, 0, 0, 1))

    def test_initial_meshes(self):
        for name, target in TARGET.items():
            _, faces = mesh(name)
            self.assertEqual(betti(ordinary(faces)), target)

    def test_every_reachable_partition(self):
        # Compare every possible next move to homology on the ORIGINAL mesh.
        # For these 1- and 2-manifolds the nonempty connected intersections
        # with zero positive Betti numbers really are contractible.
        cases = [[(i, (i+1) % 5) for i in range(5)],
                 list(combinations(range(4), 3)),
                 [(a, b, c) for a in (0, 3) for b in (1, 4) for c in (2, 5)]]
        for faces in cases:
            for rule in ('link', 'forest'):
                initial = ordinary(faces)
                labels = tuple(range(count_cells(initial)[0]))
                todo = [(initial, labels)]
                seen = set()
                checks = 0
                while todo:
                    cells, labels = todo.pop()
                    if labels in seen:
                        continue
                    seen.add(labels)
                    for a, b in indices(cells, 2):
                        checks += 1
                        after = tuple(a if x == b else x for x in labels)
                        real = geometry_check(faces, after)
                        ok = all(h[1:] == (0, 0) and
                                 (h[0] == 1 or (rule == 'forest' and len(s) > 1))
                                 for s, h in real.items())
                        self.assertEqual(allowed(cells, a, b, rule), ok)
                        nxt = merge(cells, a, b)
                        validate(nxt)
                        self.assertEqual({s: len(ids) for s, ids in nxt.items()},
                                         {s: h[0] for s, h in real.items()})
                        if ok:
                            self.assertEqual(betti(nxt), betti(initial))
                            todo.append((nxt, after))
                print('facets', len(faces), rule, 'states', len(seen), 'moves', checks)

    def test_numeric_gradient(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(7, 3))
        params = init(3, 2, rng)
        grad = model(x, params, True)
        for p, g in zip(params, grad):
            for i in np.ndindex(p.shape):
                original = p[i]
                p[i] = original + 1e-5
                plus = (model(x, params)**2).mean()
                p[i] = original - 1e-5
                minus = (model(x, params)**2).mean()
                p[i] = original
                self.assertAlmostEqual((plus-minus)/2e-5, g[i], places=7)

    def test_sampling(self):
        self.assertEqual(decision(15), 'reject')
        self.assertEqual(decision(7), 'unsafe_accept')  # Correct for a true 3-face disk.
        self.assertAlmostEqual(next(risk(.01, [100]))['unsafe_accept'], .99**100)
        for n in (100, 500, 1000, 2000, 5000, 10000):
            ell, k = bounds(n, .02, .01, .05)
            self.assertLess(ell, k)
            self.assertLessEqual(sum(binomial(n, .005)[k:]), .0125)
            self.assertLessEqual(sum(binomial(n, .0148)[:ell+1]), .0125)
        test = np.array([[40, 40, 40, x] for x in (6, 9, 12)])
        self.assertEqual(list(labels(test, 6, 12)), [1, 0, -1])


if __name__ == '__main__':
    unittest.main(verbosity=2)
