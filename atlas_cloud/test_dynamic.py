import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
if __package__:
    from .cae import ChartAE, train_experts
    from .control import Controller, Learner, Limits, Scores, measure
    from .nerve import ordinary, betti, forest_ok, merge
    from .run import evaluate_model, choose
    from .surfaces import mesh, TARGET
    from .topology import Topology
else:
    from cae import ChartAE, train_experts
    from control import Controller, Learner, Limits, Scores, measure
    from nerve import ordinary, betti, forest_ok, merge
    from run import evaluate_model, choose
    from surfaces import mesh, TARGET
    from topology import Topology


class TopologyTests(unittest.TestCase):
    def test_tetrahedron(self):
        k = ordinary([(0,1,2),(0,1,3),(0,2,3),(1,2,3)])
        h = merge(k, 0, 1)
        self.assertTrue(forest_ok(k, 0, 1))
        self.assertFalse(forest_ok(h, 2, 3))
        self.assertEqual(betti(h), (1, 0, 1))
        self.assertEqual(betti(ordinary(h)), (1, 0, 0))

    def test_all_meshes(self):
        for name in TARGET:
            m = mesh(name, 17)
            top = Topology(m, m.sample("train", 6))
            for rule in ("link", "forest"):
                path = top.path(rule)
                for cover in path.values():
                    self.assertEqual(top.audit(cover), TARGET[name])
                endpoint = path[min(path)]
                self.assertFalse(top.options(endpoint, rule)[0])

    def test_no_invalid_replay(self):
        m = mesh("circle", 8)
        t = Topology(m, m.sample("train", 4))
        self.assertIsNone(t.certify([tuple(range(t.n))]))
        self.assertIsNone(t.certify([(0,2), (1,)] + [(i,) for i in range(3,t.n)]))
        with self.assertRaises(ValueError):
            t.certify([(0,), (0,)])
        with self.assertRaises(ValueError):
            t.combine(t.start, (0,), (3,))

    def test_sampling_independence(self):
        m = mesh("torus", 12)
        v = m.sample("val", 8).x
        self.assertFalse(torch.equal(v, m.sample("train", 8).x))
        self.assertFalse(torch.equal(v, m.sample("test", 8).x))
        m.sample("test", 100)
        self.assertTrue(torch.equal(v, m.sample("val", 8).x))


class DynamicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        m = mesh("circle", 91)
        agent = Learner(m, m.sample("train", 32), m.sample("val", 48), 220, 240)
        cls.agent = agent
        path = agent.top.path("forest")
        cls.path = path
        agent.fit([path[2], path[3], path[5]])

    def test_measure_tail_and_gate(self):
        loss = np.array([[[1., 3.]], [[4., 7.]]])
        s = measure(loss, np.array([[True], [False]]), np.array([[0, 1]]))
        self.assertEqual(s, Scores(2., 4., 3., .5))
        self.assertGreater(Limits(2,4,2).risk(s), 1)
        self.assertEqual(Limits(2,4,3).risk(s), 1)
        self.assertEqual(Limits(2,4,3).risk(Scores(2, np.nan, 0, 1)), np.inf)

    def test_real_merge_and_rollback(self):
        a = self.agent
        initial = self.path[5]
        baseline = a.evaluate(self.path[3])
        ctrl = Controller(a, baseline.limits(1.1, 1.25))
        snap = a.model(initial)(a.val.x[0]).detach().clone()
        final = ctrl.adapt(initial)
        self.assertIsNotNone(final)
        self.assertLess(final.k, initial.k)
        self.assertLessEqual(ctrl.score(final), 1)
        self.assertTrue(any(e["status"] == "over_budget" for e in ctrl.events))
        self.assertTrue(all(e["risk"] <= 1 for e in ctrl.events
                            if e["move"] == "merge" and e["status"] == "applied"))
        torch.testing.assert_close(a.model(initial)(a.val.x[0]), snap)
        self.assertEqual(a.top.audit(final), TARGET["circle"])

    def test_real_split(self):
        a = self.agent
        initial = self.path[2]
        controller = Controller(a, a.evaluate(self.path[3]).limits(1.1, 1.25))
        final = controller.adapt(initial)
        self.assertTrue(any(e["move"] == "split" and e["status"] == "applied"
                            for e in controller.events))
        self.assertIsNotNone(final)
        self.assertGreater(final.k, 2)
        self.assertLessEqual(controller.score(final), 1)
        self.assertEqual(a.top.audit(final), TARGET["circle"])

    def test_impossible_budget(self):
        tag, result = choose(self.agent, self.path[3], self.path[5], self.path[2],
                             Limits(1e-14, 1e-14, 1e-14), 2, [], {})
        self.assertEqual(tag, "infeasible")
        self.assertIsNone(result)

    def test_router_inference(self):
        a = self.agent
        c = self.path[3]
        model = a.model(c)
        x = a.val.x[0]
        ids, z = model.encode(x)
        torch.testing.assert_close(model(x), model.decode(ids, z))
        torch.testing.assert_close(model.probabilities(x).sum(1), torch.ones(len(x)))
        self.assertEqual(model.transition(z, 0, 1).shape, z.shape)
        self.assertAlmostEqual(a.evaluate(c).routed, evaluate_model(model, a.val, a.top).routed, 6)
        model.zero_grad()
        model(x).square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.bank.parameters()))

    def test_save_loading(self):
        a = self.agent
        model = a.model(self.path[3])
        x = a.val.x.flatten(0, 1)
        with tempfile.TemporaryDirectory() as td:
            f = Path(td)/"check.pt"
            model.save(f, {"demo": 5})
            loaded, info = ChartAE.load(f)
            self.assertEqual(info, {"demo": 5})
            self.assertEqual(loaded.groups, model.groups)
            torch.testing.assert_close(loaded(x), model(x))

    def test_cache_order(self):
        data = [self.agent.train.x[i] for i in (0, 1)]
        batched = train_experts(data, 1, 16, 91, 20)
        single = train_experts([data[1]], 1, 16, 91, 20)
        for key, val in batched.state_dict().items():
            torch.testing.assert_close(val[1], single.state_dict()[key][0], atol=1e-6, rtol=1e-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)

