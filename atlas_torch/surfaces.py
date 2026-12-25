"""Known open stars on a circle, a sphere and a torus. Coordinates can vary by seed."""
from dataclasses import dataclass
from itertools import product
import numpy as np
import torch

TARGET = {"circle": (1, 1, 0), "sphere": (1, 0, 1), "torus": (1, 2, 1)}


@dataclass
class Sample:
    x: torch.Tensor       # [facets, examples, coordinates]
    weights: torch.Tensor # barycentric weights on each generating facet


@dataclass
class Mesh:
    name: str
    vertices: np.ndarray
    faces: list
    seed: int

    @property
    def latent(self):
        return len(self.faces[0])-1

    def sample(self, split, n, device="cpu"):
        if n < 1:
            raise ValueError("points per facet must be positive")
        # Independent streams, even if a different split changes size.
        code = {"train": 1, "val": 2, "test": 3}[split]
        rng = np.random.default_rng([self.seed, code, 413])
        w = rng.dirichlet(np.ones(self.latent+1), (len(self.faces), n))
        x = w @ self.vertices[np.asarray(self.faces)]
        r = x.reshape(-1, 2 if self.name == "torus" else x.shape[-1])
        r /= np.linalg.norm(r, axis=1, keepdims=True).clip(min=1e-12)
        return Sample(torch.tensor(r.reshape(x.shape), device=device, dtype=torch.float32),
                      torch.tensor(w, device=device, dtype=torch.float32))


def mesh(name, seed):
    rng = np.random.default_rng([seed, 0, 413])

    def circle(n):
        theta = (np.arange(n) + rng.uniform(-.10, .10, n))*(2*np.pi/n)
        return np.stack([np.cos(theta), np.sin(theta)], axis=1)

    if name == "circle":
        n = 14
        return Mesh(name, circle(n), [(i, (i+1) % n) for i in range(n)], seed)
    if name == "sphere":
        coords = list(np.vstack([np.eye(3), -np.eye(3)]))
        mids, faces = {}, []

        def midpoint(i, j):
            e = tuple(sorted((i, j)))
            if e not in mids:
                mids[e] = len(coords)
                ratio = rng.uniform(.42, .58)
                point = ratio * coords[e[0]] + (1-ratio) * coords[e[1]]
                coords.append(point / np.linalg.norm(point))
            return mids[e]
        for a, b, c in product((0, 3), (1, 4), (2, 5)):
            u, v, w = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            faces.extend([(a, u, w), (b, v, u), (c, w, v), (u, v, w)])
        return Mesh(name, np.array(coords), faces, seed)
    if name == "torus":
        n = 6
        points = np.array([np.r_[x, y] for x, y in product(circle(n), circle(n))])
        faces = []

        def index(i, j):
            return (i % n)*n + j % n
        for i, j in product(range(n), repeat=2):
            a, b = index(i, j), index(i+1, j)
            c, d = index(i+1, j+1), index(i, j+1)
            if rng.random() < .5:
                faces.extend([(a, b, c), (a, c, d)])
            else:
                faces.extend([(a, b, d), (b, c, d)])
        return Mesh(name, points, faces, seed)
    raise ValueError(name)

