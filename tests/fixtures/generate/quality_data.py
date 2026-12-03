"""Small fixed datasets and embedding-quality measures shared by tsne.py and
pacmap_reference.py.

Margin rule, fixed before any raso value was computed: the reference is run for
20 seeds, and a raso mean over 10 seeds must lie within one full observed range
(max - min of those 20) of the reference mean.
"""

import numpy as np
from sklearn.datasets import make_blobs, make_s_curve
from sklearn.manifold import trustworthiness
from sklearn.neighbors import NearestNeighbors

SEEDS = range(20)
NEIGHBORS = 10


def datasets():
    x, _ = make_blobs(
        n_samples=150, n_features=10, centers=5, cluster_std=2.5, random_state=0
    )
    yield "blobs", np.round(x, 5)
    x, _ = make_s_curve(n_samples=200, noise=0.05, random_state=0)
    yield "s_curve", np.round(x, 5)
    rng = np.random.default_rng(20261202)
    top = rng.normal(scale=8, size=(3, 12))
    sub = np.repeat(top, 3, axis=0) + rng.normal(scale=2.5, size=(9, 12))
    x = np.repeat(sub, 20, axis=0) + rng.normal(scale=1.0, size=(180, 12))
    yield "nested", np.round(x, 5)


def preservation(x, y, k=NEIGHBORS):
    def graph(z):
        return NearestNeighbors(n_neighbors=k).fit(z).kneighbors(return_distance=False)

    return float(
        np.mean(
            [len(set(a) & set(b)) / k for a, b in zip(graph(x), graph(y), strict=True)]
        )
    )


def measure(x, y):
    return {
        "trustworthiness": float(trustworthiness(x, y, n_neighbors=NEIGHBORS)),
        "preservation": preservation(x, y),
    }


def summarise(runs):
    out = {}
    for key in runs[0]:
        values = [r[key] for r in runs]
        out[key] = {
            "values": values,
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)),
            "min": float(min(values)),
            "max": float(max(values)),
            "margin": float(max(values) - min(values)),
        }
    return out
