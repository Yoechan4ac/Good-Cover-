"""Landmark covers of unlabelled point clouds. No torch, manifold name or target Betti input."""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
if __package__:
    from .nerve import ordinary, betti, subsets
else:
    from nerve import ordinary, betti, subsets

SCALES = tuple(round(1.05 + .05*i, 2) for i in range(14))
MAX_ORDER = 7


def read_points(path, header=False):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        a = np.load(path, allow_pickle=False)
    else:
        a = np.loadtxt(path, delimiter=",", ndmin=2, skiprows=int(header), encoding="utf-8-sig")
    return check_points(a)


def check_points(x):
    x = np.asarray(x)
    if np.iscomplexobj(x):
        raise ValueError("real coordinates required")
    x = x.astype(np.float64)
    if x.ndim != 2 or not min(x.shape) or not np.isfinite(x).all():
        raise ValueError("expected a finite nonempty N x D matrix")
    return x


def normalize(x):
    center = x.mean(0)
    scale = float(np.sqrt(np.mean(np.sum((x-center)**2, axis=1))))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("degenerate scale; check point coordinates")
    return (x-center)/scale, center, scale


def empirical_betti(cells):
    h = list(betti(cells))
    while len(h) > 3 and not h[-1]:
        h.pop()
    return tuple(h)


def maximal_faces(mask):
    """Use actual joint witnesses, not the clique completion of pairwise overlaps."""
    packed, freq = np.unique(np.packbits(mask, axis=1), axis=0, return_counts=True)
    patterns = np.unpackbits(packed, axis=1, count=mask.shape[1])
    stable = sorted((tuple(int(i) for i in np.flatnonzero(row)), int(n))
                    for row, n in zip(patterns, freq))
    counts = dict(stable)
    if () in counts:
        raise ValueError("uncovered point")
    proper = {tuple(sorted(s)) for f in counts for s in subsets(f) if len(s) < len(f)}
    faces = [f for f in counts if f not in proper]
    return faces, [counts[f] for f in faces]


def estimate_dimension(x, nb):
    """Median number of local singular directions explaining 92 percent of variance."""
    pick = np.linspace(0, len(x)-1, min(400, len(x)), dtype=int)
    patches = x[nb[pick]]
    patches -= patches.mean(1, keepdims=True)
    eig = np.linalg.eigvalsh(patches @ patches.transpose(0, 2, 1))[:, ::-1].clip(0)
    dims = 1+(eig.cumsum(1) < .92*eig.sum(1, keepdims=True)).sum(1)
    return max(1, min(x.shape[1], int(np.median(dims))))


def graph(x, k):
    dist, neighbors = cKDTree(x).query(x, k=k+1)
    idx = neighbors[:, 1:]
    if not np.isfinite(dist).all() or (dist[:, 1] <= 0).any():
        raise ValueError("neighbour distance underflow or overflow; rescale coordinates")
    adj = csr_matrix((dist[:, 1:].ravel(), (np.repeat(np.arange(len(x)), k), idx.ravel())),
                     shape=(len(x), len(x)))
    return adj.maximum(adj.T).tocsr(), neighbors


def landmarks(x, adj, nc, labels, count):
    """One seed per component, followed by global farthest-first traversal."""
    if nc > count:
        raise ValueError(f"{nc} graph components for {count} centers; increase charts or neighbors")
    first = []
    for c in range(nc):
        nodes = np.flatnonzero(labels == c)
        dev = x[nodes] - x[nodes].mean(0)
        first.append(int(nodes[(dev**2).sum(1).argmin()]))
    distances = np.empty((len(x), count))
    ids = []
    best = np.full(len(x), np.inf)
    for j in range(count):
        v = first[j] if j < len(first) else int(best.argmax())
        ids.append(v)
        distances[:, j] = dijkstra(adj, directed=True, indices=v)
        best = np.minimum(best, distances[:, j])
    owner = distances.argmin(1)
    radius = np.zeros(count)
    np.maximum.at(radius, owner, best)
    pair = distances[ids].copy()
    np.fill_diagonal(pair, np.inf)
    spacing = pair.min(1)
    radius = np.maximum(radius, np.where(np.isfinite(spacing), .5*spacing, 0))
    radius[radius == 0] = 1.  # singleton graph component: all other distances are infinite
    return np.array(ids), distances/radius, radius


def scan(dist, ncomp, scales, cap=MAX_ORDER):
    """Select a contiguous Betti plateau, keeping every order of the selected nerve."""
    records = []
    for alpha in scales:
        active = dist <= alpha
        order = int(active.sum(1).max())
        rec = dict(scale=float(alpha), order=order, admissible=order <= cap, span=0)
        records.append(rec)
        if order > cap:
            continue
        faces, counts = maximal_faces(active)
        h = empirical_betti(ordinary(faces))
        rec.update(betti=h, maximal=len(faces), single_witness=counts.count(1),
                   mean_overlap=float(active.sum(1).mean()), min_support=min(counts))
    valid = [i for i,v in enumerate(records) if v["admissible"]]
    if not valid:
        return None, records
    for i in valid:
        a = b = i
        while a > 0 and records[a-1].get("betti") == records[i]["betti"]:
            a -= 1
        while b+1 < len(records) and records[b+1].get("betti") == records[i]["betti"]:
            b += 1
        records[i].update(span=b-a+1, interior=min(i-a, b-i))
    def key(i):
        r = records[i]
        return (r["betti"][0] == ncomp, r["span"], r["interior"],
                -r["single_witness"]/r["maximal"], r["min_support"], -i)
    selected = max(valid, key=key)
    records[selected]["selected"] = True
    return records[selected], records


def overlap_diagnostics(adj, mask, faces):
    """Necessary connectivity check on an induced graph, not a contractibility proof."""
    records = []
    for s in sorted(ordinary(faces), key=lambda face: (len(face), sorted(face))):
        ids = np.flatnonzero(mask[:, sorted(s)].all(1))
        count = connected_components(adj[ids][:, ids], directed=False, return_labels=False)
        records.append(dict(charts=sorted(s), support=len(ids), components=int(count)))
    return records


@dataclass
class PointCover:
    points: np.ndarray       # unique, standardized training points, lexicographic order
    center: np.ndarray
    scale: float
    inverse: np.ndarray      # input row -> unique point id
    landmarks: np.ndarray    # chart -> unique point id
    radius: np.ndarray
    active: np.ndarray       # [unique points,K], boolean
    weights: np.ndarray      # partition of unity on the observed points
    faces: list              # maximal simplices of the observed nerve
    report: dict

    @property
    def latent(self):
        return self.report["latent"]

    @property
    def membership(self):
        return self.active[self.inverse]

    def transform(self, raw):
        x = check_points(raw)
        if x.shape[1] != self.points.shape[1]:
            raise ValueError("wrong coordinate dimension")
        return (x-self.center)/self.scale

    def extend(self, raw):
        """Frozen nearest-training-point extension. Does not change the fitted nerve."""
        d, i = cKDTree(self.points).query(self.transform(raw), k=1)
        return self.active[i], self.weights[i], d*self.scale

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(folder/"cover.npz", points=self.points, center=self.center,
                            scale=self.scale, inverse=self.inverse, landmarks=self.landmarks,
                            radius=self.radius, active=self.active, weights=self.weights)
        doc = dict(self.report, faces=self.faces, landmark_indices=self.landmarks.tolist())
        (folder/"cover.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2,
                                                    allow_nan=False), encoding="utf-8")

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        doc = json.loads((folder/"cover.json").read_text(encoding="utf-8"))
        faces = [tuple(f) for f in doc.pop("faces")]
        doc.pop("landmark_indices")
        with np.load(folder/"cover.npz", allow_pickle=False) as data:
            arrays = dict(data)
        arrays["scale"] = float(arrays["scale"])
        return cls(**arrays, faces=faces, report=doc)


def fit_cover(raw, *, neighbors=None, charts=None, dim=None, scale=None):
    """Fit using training coordinates alone. No labels, mesh, target topology or test data."""
    x = check_points(raw)
    unique, inverse = np.unique(x, axis=0, return_inverse=True)
    n, ambient = unique.shape
    if n < 8:
        raise ValueError("at least 8 distinct points are required")
    z, center, unit = normalize(unique)
    k = min(n-1, max(8, min(18, int(np.ceil(np.log2(n)))+2))) if neighbors is None else neighbors
    if not 2 <= k < n:
        raise ValueError("neighbors must be >=2 and smaller than the number of unique points")
    adj, nb = graph(z, k)
    latent = estimate_dimension(z, nb) if dim is None else dim
    if not 1 <= latent <= ambient:
        raise ValueError("latent dimension must be between one and the ambient dimension")
    nc, labels = connected_components(adj, directed=False)
    nc = int(nc)
    m = min(n, 64, max(nc, min(max(4, n//7), int(np.ceil(np.sqrt(n)))))) if charts is None else charts
    if not 2 <= m <= n:
        raise ValueError("charts must be between 2 and the number of unique points")
    if scale is not None and (not np.isfinite(scale) or scale < 1):
        raise ValueError("scale must be finite and at least 1")
    grid = SCALES if scale is None else (float(scale),)
    notes = []
    options = [m]
    if charts is None:
        options.extend([max(nc, 3, round(m*.8)), min(64, n, round(m*1.25))])
    candidates, scans = {}, {}
    sizes = list(dict.fromkeys(options))
    # If every initial candidate is too dense, reduce the number of centers,
    # preserving the intersection order of each actual cover we evaluate.
    while sizes:
        size = sizes.pop(0)
        ids, ratios, base = landmarks(z, adj, nc, labels, size)
        best, records = scan(ratios, nc, grid)
        scans[str(size)] = records
        if best is not None:
            candidates[size] = best
        if not sizes and not candidates and charts is None:
            minimum = min(map(int, scans))
            smaller = max(2, nc, int(.75*minimum))
            if smaller < minimum:
                sizes.append(smaller)
                if smaller not in options and not notes:
                    notes.append("Dense overlaps: reduced the number of landmarks and retried.")
    if not candidates:
        raise ValueError("All candidate covers exceed order 7. Try fewer charts or --scale 1.0."
                         " No intersections were silently truncated.")
    def key(size):
        candidate = candidates[size]
        h = candidate["betti"]
        agreement = sum(v["betti"] == h for v in candidates.values())
        return (h[0] == nc, agreement, candidate["span"],
                -candidate["single_witness"]/candidate["maximal"], -abs(size-m))
    m = max(candidates, key=key)
    selected = candidates[m]
    if len({r["betti"] for r in candidates.values()}) > 1:
        notes.append("Betti numbers disagree across landmark counts.")
    ids, ratios, base = landmarks(z, adj, nc, labels, m)
    alpha = selected["scale"]
    active = ratios <= alpha
    weights = np.exp(-2*(ratios/alpha)**2)*active
    weights /= weights.sum(1, keepdims=True)
    faces, counts = maximal_faces(active)
    overlaps = overlap_diagnostics(adj, active, faces)
    disconnected = sum(t["components"] > 1 for t in overlaps)
    if selected["betti"][0] != nc:
        notes.append("Nerve and kNN graph disagree on component count.")
    if nc > 1:
        notes.append("Multiple kNN components. Check whether gaps reflect sampling.")
    if selected["span"] < 3:
        notes.append("Short or untested scale plateau.")
    if min(counts) == 1:
        notes.append("Some maximal intersections have a single witness.")
    if disconnected:
        notes.append("Disconnected induced overlaps. Good-cover assumption is unverified.")
    if min(active.sum(0)) < 5:
        notes.append("Some charts have fewer than five training points.")
    if latent > 2:
        notes.append("Estimated dimension above two. Check scale and dimension explicitly.")
    report = dict(input_rows=len(x), unique_rows=n, ambient=ambient, latent=latent, neighbors=k,
                  overlap_cap=MAX_ORDER, topology_certified=False,
                  components=nc, charts=m, scale=alpha, betti=selected["betti"],
                  coverage=float(active.any(1).mean()), min_size=int(active.sum(0).min()),
                  max_order=selected["order"], plateau=selected["span"],
                  disconnected=disconnected, overlaps=overlaps, scans=scans, warnings=notes)
    return PointCover(z, center, unit, inverse.reshape(-1), ids, base*alpha*unit, active,
                      weights, faces, report)

