"""KMeans golden fixtures from scikit-learn, on data whose optimum is found from
any reasonable start (many restarts, tol = 0).

    uv run --no-project --python 3.12 --with scikit-learn==1.9.1 \
        --with scipy==1.18.1 --with numpy==2.5.5 \
        python tests/fixtures/generate/kmeans.py

Then run kmeans.R and julia/kmeans.jl, which read these inputs.
"""

import numpy as np
import sklearn
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from threadpoolctl import threadpool_limits

from _common import write

# Threaded reductions change the last bits between runs.
threadpool_limits(limits=1)


def cases():
    x, _ = make_blobs(
        n_samples=45, centers=[[0, 0], [10, 0], [4, 9]], cluster_std=0.8, random_state=1
    )
    yield "separated", x, 3
    x, _ = make_blobs(
        n_samples=48,
        n_features=5,
        centers=4,
        cluster_std=1.0,
        center_box=(-15, 15),
        random_state=6,
    )
    yield "five_dimensional", x, 4
    x, _ = make_blobs(
        n_samples=60,
        centers=[[0, 0], [3, 0], [1.5, 2.5]],
        cluster_std=1.0,
        random_state=2,
    )
    yield "overlapping", x, 3
    yield "single_cluster", np.random.default_rng(3).normal(size=(20, 3)) + 7, 1
    yield "one_per_point", np.random.default_rng(4).normal(size=(6, 2)) * 3, 6
    yield "duplicates", np.array([[0.0, 0]] * 6 + [[5, 5]] * 3 + [[9, 0]] * 4), 3


for name, x, k in cases():
    model = KMeans(
        n_clusters=k,
        n_init=100,
        tol=0,
        max_iter=1000,
        algorithm="lloyd",
        random_state=0,
    ).fit(x)
    write(
        f"kmeans/{name}.json",
        "kmeans.py",
        {"scikit-learn": sklearn.__version__, "numpy": np.__version__},
        {
            "n_clusters": k,
            "data": x.tolist(),
            "labels": model.labels_.tolist(),
            "centers": model.cluster_centers_.tolist(),
            "inertia": model.inertia_,
        },
    )

# Lloyd traces from fixed starts: the state after 1, 2, 3 iterations and at
# convergence. Starts are data rows chosen so that several iterations follow.
ITERATIONS = [1, 2, 3, 1000]
datasets = {name: (x, k) for name, x, k in cases()}
for name, start in [
    ("overlapping", [0, 1, 2]),
    ("five_dimensional", [0, 1, 2, 3]),
    ("separated", [0, 3, 6]),
]:
    x, k = datasets[name]
    init = x[start]
    assert len(init) == k
    runs = []
    for iterations in ITERATIONS:
        model = KMeans(
            n_clusters=k,
            init=init,
            n_init=1,
            tol=0,
            max_iter=iterations,
            algorithm="lloyd",
        ).fit(x)
        runs.append(
            {
                "max_iter": iterations,
                "n_iter": model.n_iter_,
                "labels": model.labels_.tolist(),
                "centers": model.cluster_centers_.tolist(),
                "inertia": model.inertia_,
            }
        )
    write(
        f"kmeans/trace_{name}.json",
        "kmeans.py",
        {"scikit-learn": sklearn.__version__, "numpy": np.__version__},
        {"data": x.tolist(), "init": init.tolist(), "runs": runs},
    )
