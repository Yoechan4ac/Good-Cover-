"""A PyTorch chart autoencoder with a supervised vertex router and resizable experts."""
import math
from pathlib import Path
import torch
from torch import nn


def make_gate(dim, vertices):
    return nn.Sequential(nn.Linear(dim, 64), nn.Tanh(), nn.Linear(64, 64),
                         nn.Tanh(), nn.Linear(64, vertices))


def train_gate(mesh, train, steps):
    """Fit soft vertex assignments. Their sums give routing probabilities after any edit."""
    x = train.x.flatten(0, 1)
    torch.manual_seed(51000 + mesh.seed)
    gate = make_gate(x.size(-1), len(mesh.vertices)).to(x.device)
    ids = None if hasattr(train, "active") else torch.tensor(
        mesh.faces, device=x.device).repeat_interleave(train.x.shape[1], 0)
    w = train.weights.flatten(0, 1)
    opt = torch.optim.Adam(gate.parameters(), lr=.008)
    for i in range(steps):
        if i == int(.8*steps):
            opt.param_groups[0]["lr"] = .002
        batch = torch.randint(len(x), (256,), device=x.device)
        logprob = gate(x[batch]).log_softmax(-1)
        scores = logprob if ids is None else logprob.gather(1, ids[batch])
        loss = -(scores*w[batch]).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return gate.eval()


class LocalBank(nn.Module):
    """Batched independent MLPs. Axis zero selects a chart, no shared trainable weights."""
    def __init__(self, count, dim, latent, hidden, seed=0):
        super().__init__()
        gen = torch.Generator().manual_seed(81000+seed)
        self.register_buffer("center", torch.zeros(count, 1, dim))
        self.w = nn.ParameterList()
        self.b = nn.ParameterList()
        widths = (dim, hidden, latent, hidden, dim)
        for left, right in zip(widths, widths[1:]):
            init = torch.randn(left, right, generator=gen) * math.sqrt(2/(left+right))
            self.w.append(nn.Parameter(init.repeat(count, 1, 1)))
            self.b.append(nn.Parameter(torch.zeros(count, 1, right)))

    def layer(self, x, i, index=None):
        if index is None:
            return x.bmm(self.w[i]) + self.b[i]
        if isinstance(index, int):
            return x @ self.w[i][index] + self.b[i][index]
        return x.unsqueeze(1).bmm(self.w[i][index]).squeeze(1) + self.b[i][index, 0]

    def encode(self, x, index=None):
        center = self.center if index is None else self.center[index, 0]
        return self.layer(torch.tanh(self.layer(x-center, 0, index)), 1, index)

    def decode(self, z, index=None):
        center = self.center if index is None else self.center[index, 0]
        return self.layer(torch.tanh(self.layer(z, 2, index)), 3, index) + center

    def forward(self, x):
        return self.decode(self.encode(x))


def train_experts(data, latent, hidden, seed, steps, batch_size=64):
    """One [points,D] tensor per domain. Each expert sees its own uniform minibatch."""
    device, dim = data[0].device, data[0].size(-1)
    model = LocalBank(len(data), dim, latent, hidden, seed).to(device)
    model.center.copy_(torch.stack([x.mean(0) for x in data])[:, None])
    sizes = torch.tensor([len(x) for x in data], device=device)
    offsets = sizes.cumsum(0) - sizes
    gen = torch.Generator().manual_seed(91000+seed)
    u = torch.rand(steps, 1, batch_size, generator=gen).to(device)
    # Same random quantiles across groups; the result is independent of grouping order.
    idx = (u*sizes[None, :, None]).long() + offsets[None, :, None]
    points = torch.cat(data)
    opt = torch.optim.Adam(model.parameters(), lr=.005)
    for t in range(steps):
        if t == int(.8*steps):
            opt.param_groups[0]["lr"] = .001
        x = points[idx[t]]
        loss = (model(x)-x).square().mean((1, 2)).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError("nonfinite local model")
    return model.eval()


def membership(groups, n, device):
    a = torch.zeros(n, len(groups), device=device)
    for j, group in enumerate(groups):
        a[list(group), j] = 1.
    if not torch.all(a.sum(1) == 1):
        raise ValueError("expected a partition of vertex ids")
    return a


class ChartAE(nn.Module):
    """Input [B,D]. encode returns (chart index, z); forward needs no face labels."""
    def __init__(self, gate, bank, groups):
        super().__init__()
        self.gate, self.bank = gate, bank
        self.groups = tuple(tuple(g) for g in groups)
        self.register_buffer("assignment", membership(groups, gate[-1].out_features,
                                                      bank.center.device))

    def probabilities(self, x):
        return self.gate(x).softmax(-1) @ self.assignment

    def encode(self, x):
        ids = self.probabilities(x).argmax(1)
        return ids, self.bank.encode(x, ids)

    def decode(self, ids, z):
        return self.bank.decode(z, ids)

    def transition(self, z, src, dst):
        """D_src followed by E_dst. Only meaningful on the overlap."""
        return self.bank.encode(self.bank.decode(z, src), dst)

    def forward(self, x):
        return self.decode(*self.encode(x))

    def save(self, path, meta):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        spec = dict(groups=self.groups, dim=self.bank.center.shape[-1],
                    hidden=self.bank.w[0].shape[2], latent=self.bank.w[1].shape[2])
        torch.save(dict(spec=spec, meta=meta, state=self.state_dict()), path)

    @classmethod
    def load(cls, path, device="cpu"):
        bundle = torch.load(path, map_location="cpu", weights_only=True)
        spec = bundle["spec"]
        g = spec["groups"]
        gate = make_gate(spec["dim"], sum(map(len, g)))
        bank = LocalBank(len(g), spec["dim"], spec["latent"], spec["hidden"])
        model = cls(gate, bank, g)
        model.load_state_dict(bundle["state"])
        return model.eval().to(device), bundle["meta"]

