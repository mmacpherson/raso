"""umap-learn's fuzzy graph on small fixed datasets, for the crate's graph tests
in src/projection/umap/graph.rs (the neighbour-count convention).

    uv run --no-project --python 3.12 --with scikit-learn==1.9.1 \
        --with scipy==1.18.1 --with numpy==2.5.5 --with numba==0.68.1 \
        --with umap-learn==0.6.0 python tests/fixtures/generate/umap_graph.py

umap-learn counts each point as its own first neighbour, so its
`n_neighbors = k + 1` uses as many other points as raso's `n_neighbors = k`.
That converts the count; the graphs still differ in their weights (the tests
say how much). Each case stores the input and
umap-learn's graph at `umap_n_neighbors`, unpruned: `fuzzy_simplicial_set` on
exact Euclidean distances, which is what `UMAP.fit` uses below 4096 samples
(metric="precomputed" on `pairwise_distances`). umap-learn computes the
memberships in float32; the weights are stored as those float32 values.

swiss_roll_240 is the web demo's swiss-roll generator (web/src/lib/datasets.ts,
makeSwissRoll: mulberry32(7), Box-Muller noise) at 240 points, where the
neighbour count decides whether UMAP unrolls it; blobs and s_curve are the
quality datasets of the reference suite. Two six-point cases cover duplicates:
exact duplicates, and near-duplicate clusters, where the correspondence fails
(see `difference`).
"""

import math
from importlib.metadata import version

import numpy as np
from sklearn.metrics import pairwise_distances
from umap.umap_ import fuzzy_simplicial_set

from _common import write
from quality_data import datasets


def mulberry32(seed):
    a = seed & 0xFFFFFFFF

    def imul(x, y):
        return (x * y) & 0xFFFFFFFF

    def rng():
        nonlocal a
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        t = imul(a ^ (a >> 15), 1 | a)
        t = ((t + imul(t ^ (t >> 7), 61 | t)) & 0xFFFFFFFF) ^ t
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296

    return rng


def swiss_roll(n):
    rng = mulberry32(7)

    def normal():
        u1 = max(rng(), 1e-12)
        u2 = rng()
        return math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)

    x = np.empty((n, 3))
    for i in range(n):
        t = 1.5 * math.pi * (1 + 2 * (i / n))
        y = rng() * 10
        x[i, 0] = t * math.cos(t) + normal() * 0.35
        x[i, 1] = y + normal() * 0.35
        x[i, 2] = t * math.sin(t) + normal() * 0.35
    return x


def case(name, x, raso_k, difference=None):
    graph, _, _ = fuzzy_simplicial_set(
        pairwise_distances(x), raso_k + 1, np.random.RandomState(0), "precomputed"
    )
    graph = graph.tocoo()
    graph.sum_duplicates()
    graph.eliminate_zeros()
    order = np.lexsort((graph.col, graph.row))
    return {
        "name": name,
        "difference": difference,
        "raso_n_neighbors": raso_k,
        "umap_n_neighbors": raso_k + 1,
        "x": x.tolist(),
        "rows": graph.row[order].tolist(),
        "cols": graph.col[order].tolist(),
        "weights": graph.data[order].astype(float).tolist(),
    }


data = dict(datasets())
cases = [
    case("swiss_roll_240", swiss_roll(240), 14),
    case("swiss_roll_240_k4", swiss_roll(240), 4),
    # raso 2: its target log2(2) = 1 leaves the second neighbour's membership
    # to the bandwidth floor, so the floor rule decides it.
    case("swiss_roll_240_k2", swiss_roll(240), 2),
    case("blobs", data["blobs"], 14),
    case("s_curve", data["s_curve"], 9),
    # Distinct points where the bandwidth floor binds (after Codex's case on
    # PR #61): umap-learn's row mean counts the point's own zero distance, so
    # its floor is k / (k + 1) of the mean over the k neighbours. Steps of
    # 2**-12 are exact in float32, in which umap-learn's smooth_knn_dist runs.
    case(
        "floor_active",
        np.array([[0.0], [1.0], [1 + 2**-12], [1 + 2**-11], [1 + 3 * 2**-12], [2.0]]),
        4,
    ),
    # Documented differences, where matching the count does not match the
    # graph. Near-duplicate clusters: raso's target leaves some memberships
    # at or below 1e-10, which raso drops and umap-learn keeps.
    case(
        "near_duplicates",
        np.array([[0], [0.001], [0.0027], [1], [1.0013], [1.0031]]),
        3,
        "edges",
    ),
    # Exact duplicates: rho is the nearest *positive* distance and the sigma
    # floor is relative to the mean distance in both libraries (raso since
    # 0.4.1), so with umap-learn's target the weights agree; with raso's own
    # target some memberships fall to 1e-10 or below and raso drops them.
    case(
        "duplicates",
        np.array([[0.0], [0.0], [1.0], [2.0], [3.0], [10.0]]),
        3,
        "edges",
    ),
]
packages = {
    name: version(name) for name in ["umap-learn", "numba", "numpy", "scikit-learn"]
}
write("umap/fuzzy_graph.json", "umap_graph.py", packages, {"cases": cases})
