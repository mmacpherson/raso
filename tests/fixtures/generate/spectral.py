"""Spectral embedding golden fixtures from scikit-learn and SciPy.

    uv run --no-project --python 3.12 --with scikit-learn==1.9.1 \
        --with scipy==1.18.1 --with numpy==2.5.5 \
        python tests/fixtures/generate/spectral.py

Then run julia/manifold/spectral.jl, which reads these inputs.

Embeddings are compared on one shared affinity matrix. `affinity_same_k` and
`affinity_k_plus_one` record scikit-learn's own nearest-neighbour affinity, which
counts each point among its neighbours.
"""

import numpy as np
import scipy
import sklearn
from scipy.linalg import eigh
from sklearn.datasets import make_moons, make_swiss_roll
from sklearn.manifold import SpectralEmbedding, spectral_embedding
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.neighbors import kneighbors_graph

from _common import write


def knn_affinity(x, k):
    directed = kneighbors_graph(x, k, include_self=False).toarray()
    return 0.5 * (directed + directed.T)


def sklearn_affinity(x, k):
    model = SpectralEmbedding(n_neighbors=k, affinity="nearest_neighbors")
    model.fit(x)
    a = model.affinity_matrix_.toarray()
    np.fill_diagonal(a, 0)
    return a


def cases():
    x, _ = make_swiss_roll(n_samples=36, noise=0.05, random_state=7)
    yield "knn_swiss_roll", x, 7, knn_affinity(x, 7), 3
    x, _ = make_moons(n_samples=34, noise=0.05, random_state=8)
    yield "knn_moons", x, 8, knn_affinity(x, 8), 2
    rng = np.random.default_rng(20261202)
    x = rng.normal(size=(24, 4))
    yield "knn_gaussian", x, 5, knn_affinity(x, 5), 3
    a = rbf_kernel(x, gamma=0.3)
    np.fill_diagonal(a, 0)
    # rbf_kernel is symmetric only to rounding; raso requires exact symmetry.
    as_computed["weighted_rbf"] = a
    a = 0.5 * (a + a.T)
    yield "weighted_rbf", None, None, a, 3


# The weighted affinity before symmetrising, recorded alongside it.
as_computed = {}
for name, x, neighbors, affinity, k in cases():
    degrees = affinity.sum(1)
    laplacian = np.eye(len(affinity)) - affinity / np.sqrt(np.outer(degrees, degrees))
    values = eigh(laplacian, eigvals_only=True)
    embedding = spectral_embedding(
        affinity, n_components=k, eigen_solver="arpack", random_state=0
    )
    payload = {
        "n_components": k,
        "affinity": affinity.tolist(),
        "eigenvalues": values[1 : k + 1].tolist(),
        "gap": float(np.diff(values[: k + 2]).min()),
        "embedding": embedding.tolist(),
    }
    if x is not None:
        payload["n_neighbors"] = neighbors
        payload["data"] = x.tolist()
        payload["affinity_same_k"] = sklearn_affinity(x, neighbors).tolist()
        payload["affinity_k_plus_one"] = sklearn_affinity(x, neighbors + 1).tolist()
    if x is None:
        payload["affinity_as_computed"] = as_computed[name].tolist()
    write(
        f"spectral/{name}.json",
        "spectral.py",
        {
            "scikit-learn": sklearn.__version__,
            "scipy": scipy.__version__,
            "numpy": np.__version__,
        },
        payload,
    )
