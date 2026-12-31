"""Regression tests for empirical covers and their PyTorch adapter."""
import tempfile
from pathlib import Path
import unittest
import numpy as np
if __package__:
    from .cover import fit_cover, maximal_faces, PointCover, read_points, scan
    from .examples import points
    from .cloud import split_rows, samples, CloudMesh
else:
    from cover import fit_cover, maximal_faces, PointCover, read_points, scan
    from examples import points
    from cloud import split_rows, samples, CloudMesh


class CoverTests(unittest.TestCase):
    def test_cycle_is_not_filled(self):
        mask = np.array([[1,1,0],[1,0,1],[0,1,1],[1,0,0]], dtype=bool)
        f, _ = maximal_faces(mask)
        self.assertEqual(set(f), {(0,1),(0,2),(1,2)})
        a = fit_cover(points("circle", 800, 43))
        self.assertEqual(tuple(a.report["betti"]), (1,1,0))
        self.assertTrue(a.membership.any(1).all())
        np.testing.assert_allclose(a.weights.sum(1),1)
        self.assertTrue(np.array_equal(a.weights > 0,a.active))

    def test_distinct_components(self):
        a = points("circle", 300, 45)
        b = a + [9.,0.]
        c = fit_cover(np.vstack([a,b]))
        self.assertEqual(c.report["components"],2)
        self.assertFalse((c.membership[:300].any(0)&c.membership[300:].any(0)).any())
        self.assertEqual(c.report["betti"][0],2)

    def test_duplicate_rows_and_permutation(self):
        x = points("sphere", 300, 44)
        a = fit_cover(x, charts=15, dim=2, neighbors=10)
        b = fit_cover(np.vstack([x[::-1], x[0]]), charts=15, dim=2, neighbors=10)
        self.assertTrue(np.array_equal(a.membership[::-1],b.membership[:-1]))
        self.assertTrue(np.array_equal(a.membership[0],b.membership[-1]))
        self.assertEqual(a.faces,b.faces)
        codes = split_rows(np.vstack([x,x]),41)
        self.assertTrue(np.array_equal(codes[:300],codes[300:]))

    def test_persistence_and_extension(self):
        x = points("circle", 320, 42)
        a = fit_cover(x)
        with tempfile.TemporaryDirectory() as tmp:
            a.save(tmp)
            b = PointCover.load(tmp)
            self.assertEqual(a.faces, b.faces)
            mask, w, d = b.extend(x)
            np.testing.assert_array_equal(a.membership,mask)
            np.testing.assert_allclose(w,a.weights[a.inverse])
            np.testing.assert_allclose(d,0.,atol=1e-10)
            np.save(Path(tmp)/"a.npy",x)
            np.testing.assert_array_equal(read_points(Path(tmp)/"a.npy"),x)
            np.savetxt(Path(tmp)/"a.csv",x,delimiter=",",header="x,y",comments="")
            np.testing.assert_allclose(read_points(Path(tmp)/"a.csv",header=True),x)

    def test_ambiguity_is_reported(self):
        r = fit_cover(points("circle",300,4),scale=1.3)
        self.assertEqual(r.report["plateau"],1)
        self.assertTrue(r.report["warnings"])
        best, records = scan(np.ones((10,8)),1,[1.1])
        self.assertIsNone(best)
        self.assertFalse(records[0]["admissible"])

    def test_invalid_data(self):
        for x in [np.ones((20,2)), np.array([[1,np.nan]]), np.array([]), [[1,2],[3,4]]]:
            with self.assertRaises(ValueError):
                fit_cover(x)
        for kwargs in [dict(charts=200),dict(scale=.9),dict(dim=4),dict(neighbors=100)]:
            with self.assertRaises(ValueError):
                fit_cover(points("circle",100,13),**kwargs)

    def test_dense_fallback(self):
        x = np.random.default_rng(1234).normal(size=(500, 64))
        c = fit_cover(x)
        self.assertLessEqual(int(c.active.sum(1).max()),7)
        self.assertTrue(c.active.any(1).all())
        self.assertFalse(c.report["topology_certified"])
        self.assertTrue(any("Dense overlaps" in w for w in c.report["warnings"]))

    def test_held_out_isolation(self):
        x = points("disk",400,5)
        fold = split_rows(x,17)
        a = fit_cover(x[fold==0])
        h = a.active.copy()
        mask, w, d = a.extend(x[fold!=0]+100.)
        self.assertTrue(mask.any(1).all())
        np.testing.assert_allclose(w.sum(1),1.)
        self.assertGreater(d.min(),50)
        np.testing.assert_array_equal(h,a.active)

    def test_cloud_training(self):
        import torch
        if __package__:
            from .control import Learner, Controller
            from .run import evaluate_model
        else:
            from control import Learner, Controller
            from run import evaluate_model
        torch.set_num_threads(1)
        raw = points("circle",400,71)
        a = fit_cover(raw[:300],charts=12)
        layout = CloudMesh(a.points[a.landmarks],a.faces,a.latent,71)
        agent = Learner(layout,samples(a),samples(a,raw[300:370]),40,40)
        c = agent.top.start
        self.assertEqual(agent.top.initial_betti,tuple(a.report["betti"]))
        s = agent.evaluate(c)  # cold cache must train despite no_grad evaluation
        model = agent.model(c)
        self.assertAlmostEqual(s.local,evaluate_model(model,agent.val,agent.top).local,6)
        self.assertTrue(np.isfinite(evaluate_model(model,samples(a,raw[370:]),agent.top).routed))
        ctl = Controller(agent,s.limits(2,2),2)
        result = ctl.adapt(c)
        self.assertIsNotNone(result)
        self.assertEqual(agent.top.audit(result),tuple(a.report["betti"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)

