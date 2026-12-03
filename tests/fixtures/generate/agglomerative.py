"""Agglomerative golden fixtures from scikit-learn, SciPy and fastcluster.

Run from the repository root:

    uv run --no-project --python 3.12 --with scikit-learn==1.9.1 \
        --with scipy==1.18.1 --with numpy==2.5.5 --with fastcluster==1.3.0 \
        python tests/fixtures/generate/agglomerative.py

Then run tests/fixtures/generate/agglomerative.R, which reads these inputs.

Merge trees are stored as rows of two child node ids (leaves 0..n-1, merge i
creates node n+i), the convention shared by scikit-learn, SciPy and raso.
"""

import fastcluster
import numpy as np
import scipy
import sklearn
from scipy.cluster import hierarchy
from scipy.spatial.distance import pdist
from sklearn.cluster import AgglomerativeClustering

from _common import write

CUTS = [2, 3, 5]
SCIPY_METRIC = {"euclidean": "euclidean", "manhattan": "cityblock", "cosine": "cosine"}


def cases():
    rng = np.random.default_rng(20261202)
    centers = np.array([[0.0, 0, 0], [6, 1, 0], [0, 7, 3]])
    blobs = centers[np.arange(24) % 3] + rng.normal(size=(24, 3))
    yield "blobs", blobs, ["euclidean", "manhattan", "cosine"]
    yield (
        "uniform_2d",
        rng.uniform(-1, 1, size=(30, 2)),
        ["euclidean", "manhattan", "cosine"],
    )
    yield "high_dim", rng.normal(size=(16, 30)), ["euclidean", "manhattan", "cosine"]
    # Exact ties. Cosine is omitted: collinear integer points give ties that
    # differ only by rounding noise, which is not a meaningful comparison.
    grid = np.array([[i, j] for i in range(5) for j in range(4)], dtype=float)
    yield "tied_grid", grid, ["euclidean", "manhattan"]
    dup = np.array(
        [[0, 0], [0, 0], [0, 0], [3, 0], [3, 0], [0, 4], [0, 4], [9, 9]], dtype=float
    )
    yield "duplicates", dup, ["euclidean", "manhattan"]


def tree(z):
    children = np.sort(z[:, :2].astype(int), axis=1)
    return {"children": children.tolist(), "distances": z[:, 2].tolist()}


for name, x, metrics in cases():
    runs = []
    for metric in metrics:
        linkages = ["single", "complete", "average"]
        if metric == "euclidean":
            linkages.append("ward")
        for linkage in linkages:
            references = {}
            model = AgglomerativeClustering(
                n_clusters=2, metric=metric, linkage=linkage, compute_distances=True
            ).fit(x)
            references["sklearn"] = {
                "children": np.sort(model.children_, axis=1).tolist(),
                "distances": model.distances_.tolist(),
                "labels": [
                    AgglomerativeClustering(
                        n_clusters=k, metric=metric, linkage=linkage
                    )
                    .fit_predict(x)
                    .tolist()
                    for k in CUTS
                ],
            }
            condensed = pdist(x, SCIPY_METRIC[metric])
            for library, function in [
                ("scipy", hierarchy.linkage),
                ("fastcluster", fastcluster.linkage),
            ]:
                z = function(condensed.copy(), method=linkage)
                references[library] = tree(z)
                references[library]["labels"] = [
                    hierarchy.cut_tree(z, n_clusters=k)[:, 0].tolist() for k in CUTS
                ]
            runs.append(
                {"metric": metric, "linkage": linkage, "references": references}
            )
    write(
        f"agglomerative/{name}.json",
        "agglomerative.py",
        {
            "scikit-learn": sklearn.__version__,
            "scipy": scipy.__version__,
            "fastcluster": fastcluster.__version__,
            "numpy": np.__version__,
        },
        {"data": x.tolist(), "cuts": CUTS, "runs": runs},
    )
