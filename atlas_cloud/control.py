"""Validation-only search. Test points are neither stored here nor used in proposals."""
from dataclasses import dataclass
import numpy as np
import torch
if __package__:
    from .cae import train_gate, train_experts, LocalBank, ChartAE, membership
    from .topology import Topology
else:
    from cae import train_gate, train_experts, LocalBank, ChartAE, membership
    from topology import Topology


@dataclass(frozen=True)
class Scores:
    local: float
    routed: float
    tail: float
    hit: float

    def limits(self, factor, tail_factor):
        if min(factor, tail_factor) <= 0:
            raise ValueError("positive multipliers required")
        return Limits(self.local*factor, self.routed*factor, self.tail*tail_factor)


@dataclass(frozen=True)
class Limits:
    local: float
    routed: float
    tail: float

    def __post_init__(self):
        if not all(np.isfinite(z) and z > 0 for z in (self.local, self.routed, self.tail)):
            raise ValueError("budgets must be positive finite numbers")

    def risk(self, s):
        ratios = (s.local/self.local, s.routed/self.routed, s.tail/self.tail)
        if not all(np.isfinite(x) for x in ratios):
            return float("inf")
        return max(ratios)


def measure(errors, active, ids):
    """errors [K,F,N], active [K,F], ids [F,N]. Uniform over facets and samples."""
    if not np.all(active.sum(0)):
        raise ValueError("uncovered facet")
    local = ((errors*active[:, :, None]).sum(0)/active.sum(0)[:, None]).ravel()
    chosen = np.take_along_axis(errors, ids[None, :, :], axis=0)[0]
    hits = active[ids, np.arange(ids.shape[0])[:, None]]
    n_tail = int(np.ceil(.05*len(local)))
    return Scores(float(local.mean()), float(chosen.mean()),
                  float(np.partition(local, -n_tail)[-n_tail:].mean()), float(hits.mean()))


class Learner:
    """Memoized expert training is possible because the gate and unchanged experts freeze."""
    def __init__(self, mesh, train, val, steps=480, gate_steps=700, hidden=16):
        self.top = Topology(mesh, train)
        self.mesh, self.train, self.val = mesh, train, val
        self.device, self.steps, self.hidden = train.x.device, steps, hidden
        self.gate = train_gate(mesh, train, gate_steps)
        with torch.no_grad():
            self.vertex_probs = self.gate(val.x.flatten(0, 1)).softmax(-1)
        self.weights, self.err, self.flags = {}, {}, {}
        self.cache = {}

    @torch.enable_grad()
    def fit(self, covers):
        needed = sorted({g for c in covers for g in c.groups if g not in self.weights})
        for i in range(0, len(needed), 32):
            keys = needed[i:i+32]
            data = [self.train.x[self.top.facets(g)].flatten(0, 1) for g in keys]
            bank = train_experts(data, self.mesh.latent, self.hidden, self.mesh.seed, self.steps)
            with torch.no_grad():
                x = self.val.x.flatten(0, 1)
                errors = (bank(x.expand(len(keys), -1, -1))-x).square().mean(-1)
                errors = errors.view(len(keys), *self.val.x.shape[:2]).cpu().numpy()
                state = bank.state_dict()
                for j, g in enumerate(keys):
                    self.weights[g] = {key: tensor[j].clone() for key, tensor in state.items()}
                    self.flags[g] = self.top.active(self.val, g)
                    self.err[g] = errors[j].copy()

    @torch.no_grad()
    def evaluate(self, cover):
        key = cover.groups
        if key not in self.cache:
            self.fit([cover])
            mat = membership(key, self.top.n, self.device)
            ids = (self.vertex_probs @ mat).argmax(1).view(self.val.x.shape[:2]).cpu().numpy()
            errors = np.stack([self.err[g] for g in key])
            active = np.stack([self.flags[g] for g in key])
            self.cache[key] = measure(errors, active, ids)
        return self.cache[key]

    def model(self, cover):
        self.fit([cover])
        bank = LocalBank(cover.k, self.train.x.shape[-1], self.mesh.latent,
                         self.hidden).to(self.device)
        bank.load_state_dict({k: torch.stack([self.weights[g][k] for g in cover.groups])
                              for k in bank.state_dict()})
        return ChartAE(self.gate, bank, cover.groups).eval()

    def hotspots(self, cover):
        if self.top.empirical:
            # Assign validation residuals to nearest training rows for splitting.
            indices = self.val.nearest
            counts = np.bincount(indices, minlength=len(self.train.x))
            return {g: np.bincount(indices, self.err[g].mean(1)*self.flags[g],
                                   minlength=len(counts))/counts.clip(min=1)
                    for g in cover.groups}
        return {g: self.err[g].mean(1)*self.flags[g] for g in cover.groups}


class Controller:
    """Repair an infeasible layout by splits; accept only feasible compressions.

    Candidate training and topology checks never overwrite the active weights.
    Infeasible repair intermediates are private. Return None if repair stalls.
    """
    def __init__(self, learner, limits, width=4):
        self.agent = learner
        self.top = learner.top
        self.limits = limits
        self.width = width
        self.events = []
        self.history = dict(self.top.history)
        if width < 1:
            raise ValueError("width must be positive")

    def score(self, cover):
        return self.limits.risk(self.agent.evaluate(cover))

    def log(self, move, before, after, status, source="", blocked=0):
        s = self.agent.evaluate(after)
        risk = self.score(after)
        self.events.append(dict(event=len(self.events), move=move, source=source, status=status,
                                before=before.k, candidate=after.k, topology_blocked=blocked,
                                val_local=s.local, val_routed=s.routed, val_tail=s.tail,
                                risk=risk, feasible=int(risk <= 1),
                                groups=";".join(" ".join(map(str, g)) for g in after.groups)))

    def adapt(self, start):
        current = start
        self.top.audit(current)
        self.log("start", current, current, "initial")
        # K grows strictly until repair finishes, then decreases strictly.
        while self.score(current) > 1:
            options, blocked = self.top.splits(current, self.agent.hotspots(current),
                                               self.width, self.history)
            self.agent.fit([trial for _, _, trial in options])
            best = min(options, key=lambda c: self.score(c[2]), default=None)
            ok = best is not None and self.score(best[2]) < self.score(current)
            for item in options:
                src, parent, trial = item
                status = "applied" if item is best and ok else "not_selected"
                self.log("split", current, trial, status, src)
            if not ok:
                self.log("stop", current, current, "infeasible", blocked=blocked)
                return None
            self.log("audit", current, best[2], "repair", blocked=blocked)
            current = best[2]
        while True:
            choices, blocked = self.top.options(current)
            trials = []
            for _, parent, left, right in choices[:self.width]:
                trial = self.top.combine(current, left, right)
                trials.append((trial, parent, left, right))
            self.agent.fit([item[0] for item in trials])
            best = min(trials, key=lambda c: self.score(c[0]), default=None)
            ok = best is not None and self.score(best[0]) <= 1
            for item in trials:
                trial = item[0]
                status = "applied" if item is best and ok else (
                    "over_budget" if self.score(trial) > 1 else "not_selected")
                self.log("merge", current, trial, status, "pca")
            if not ok:
                self.log("stop", current, current, "feasible", blocked=blocked)
                return current
            trial, parent, left, right = best
            self.top.audit(trial)
            self.log("audit", current, trial, "certified", blocked=blocked)
            self.history[parent] = (left, right)
            current = trial

