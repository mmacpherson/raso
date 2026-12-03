"""DBSCAN golden fixtures from scikit-learn.

Run from the repository root:

    uv run --no-project --python 3.12 --with scikit-learn==1.9.1 \
        --with scipy==1.18.1 --with numpy==2.5.5 \
        python tests/fixtures/generate/dbscan.py

Then run dbscan.R and julia/dbscan.jl, which read these inputs.
"""

import numpy as np
import sklearn
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_blobs, make_moons

from _common import write

SKLEARN_METRIC = {
    "euclidean": "euclidean",
    "manhattan": "manhattan",
    "cosine": "cosine",
}


def cases():
    x, _ = make_blobs(
        n_samples=45, centers=[[0, 0], [4, 0], [2, 4]], cluster_std=0.7, random_state=3
    )
    yield (
        "blobs",
        x,
        [("euclidean", e, m) for e, m in [(0.5, 3), (0.8, 4), (1.2, 5), (2.5, 3)]]
        + [("manhattan", 1.0, 4)],
    )
    x, _ = make_moons(n_samples=40, noise=0.06, random_state=5)
    yield (
        "moons",
        x,
        [("euclidean", 0.2, 3), ("euclidean", 0.3, 4), ("manhattan", 0.35, 4)],
    )
    # Integer grid plus outliers: distances exactly equal to eps.
    grid = np.array(
        [[i, j] for i in range(4) for j in range(4)] + [[6, 1], [7, 1], [10, 10]],
        dtype=float,
    )
    yield (
        "tied_grid",
        grid,
        [("euclidean", 1.0, m) for m in (3, 4, 5, 6)] + [("manhattan", 2.0, 6)],
    )
    # Two dense runs sharing one border point.
    line = np.array([-1.9, -1.8, -1.7, -1.0, 0.0, 1.0, 1.7, 1.8, 1.9])[:, None]
    yield "shared_border", line, [("euclidean", 1.0, 4)]
    yield "shared_border_reversed", line[::-1].copy(), [("euclidean", 1.0, 4)]
    dup = np.array([[0, 0]] * 5 + [[1, 0]] * 2 + [[5, 5]] * 4 + [[9, 0]], dtype=float)
    yield (
        "duplicates",
        dup,
        [("euclidean", 0.5, 4), ("euclidean", 1.0, 3), ("euclidean", 1.0, 7)],
    )
    x = np.random.default_rng(7).normal(size=(30, 4))
    x[:15, 0] += 4
    yield "cosine", x, [("cosine", e, 4) for e in (0.05, 0.2, 0.5)]


for name, x, settings in cases():
    runs = []
    for metric, eps, min_samples in settings:
        model = DBSCAN(
            eps=eps, min_samples=min_samples, metric=SKLEARN_METRIC[metric]
        ).fit(x)
        runs.append(
            {
                "metric": metric,
                "eps": eps,
                "min_samples": min_samples,
                "labels": model.labels_.tolist(),
                "core": model.core_sample_indices_.tolist(),
            }
        )
    write(
        f"dbscan/{name}.json",
        "dbscan.py",
        {"scikit-learn": sklearn.__version__, "numpy": np.__version__},
        {"data": x.tolist(), "runs": runs},
    )


# Input of scikit-learn's test_dbscan_feature (sklearn/cluster/tests/common.py,
# generate_clustered_data with its defaults).
prng = np.random.RandomState(0)
means = np.array([[1, 1], [-1, -1], [1, -1]]) + 10
x = np.vstack([m + 0.4 * prng.randn(20, 2) for m in means])
write(
    "dbscan/sklearn_clustered_input.json",
    "dbscan.py",
    {"numpy": np.__version__},
    {"data": x.tolist()},
)

# Input of scikit-learn's test_dbscan_no_core_samples.
x = np.random.RandomState(0).rand(40, 10)
x[x < 0.8] = 0
write(
    "dbscan/sklearn_no_core_input.json",
    "dbscan.py",
    {"numpy": np.__version__},
    {"data": x.tolist()},
)
