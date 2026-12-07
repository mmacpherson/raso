"""umap-learn's fuzzy graph on small fixed datasets, for the crate's graph tests
in src/projection/umap/graph.rs (the neighbour-count convention).

    uv run --no-project --python 3.12 --with scikit-learn==1.9.1 \
        --with scipy==1.18.1 --with numpy==2.5.5 --with numba==0.68.1 \
        --with umap-learn==0.6.0 python tests/fixtures/generate/umap_graph.py

umap-learn counts each point as its own first neighbour, so its
`n_neighbors = k + 1` builds the graph raso builds with `n_neighbors = k`
(k other points). Each case stores the input and umap-learn's graph at
`umap_n_neighbors`, unpruned: `fuzzy_simplicial_set` on exact Euclidean
distances, which is what `UMAP.fit` uses below 4096 samples
(metric="precomputed" on `pairwise_distances`). umap-learn computes the
memberships in float32; the weights are stored as those float32 values.

swiss_roll_240 is the web demo's swiss-roll generator (web/src/lib/datasets.ts,
makeSwissRoll: mulberry32(7), Box-Muller noise) at 240 points, where the
neighbour count decides whether UMAP unrolls it; blobs and s_curve are the
quality datasets of the reference suite.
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


def case(name, x, raso_k):
    graph, _, _ = fuzzy_simplicial_set(
        pairwise_distances(x), raso_k + 1, np.random.RandomState(0), "precomputed"
    )
    graph = graph.tocoo()
    graph.sum_duplicates()
    graph.eliminate_zeros()
    order = np.lexsort((graph.col, graph.row))
    return {
        "name": name,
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
    case("blobs", data["blobs"], 14),
    case("s_curve", data["s_curve"], 9),
]
packages = {
    name: version(name) for name in ["umap-learn", "numba", "numpy", "scikit-learn"]
}
write("umap/fuzzy_graph.json", "umap_graph.py", packages, {"cases": cases})
