"""PaCMAP golden fixtures for inputs around and above 100 features, from pacmap
0.9.1 (Apache-2.0).

    uv run --no-project --python 3.12 --with scikit-learn==1.9.1 \
        --with scipy==1.18.1 --with numpy==2.5.5 --with pacmap==0.9.1 \
        --with faiss-cpu==1.16.0 --with numba==0.68.1 \
        python tests/fixtures/generate/pacmap_highdim.py

What the reference does to its input (source/pacmap/pacmap.py at tag v0.9.1,
https://github.com/YingfanWang/PaCMAP/blob/v0.9.1/source/pacmap/pacmap.py):

- fit casts to float32 (line 1251). apply_pca defaults to True (line 1121).
- If the metric is not hamming, there are more than 100 features (strictly) and
  apply_pca is set (line 372): subtract each column's mean (375-376) and replace
  the data by sklearn TruncatedSVD(n_components=100, random_state=seed)
  scores (377-378). That is scikit-learn's default algorithm="randomized" with
  n_iter=5 and n_oversamples=10, so it is approximate and seed dependent. Without
  random_state the seed is 0 (line 1158). No min-max scaling in this branch.
- Otherwise: subtract the global minimum, divide by the global maximum, subtract
  each column's mean (382-387), and fit PCA(n_components=2) for the start (388).
- PCA start (the default, lines 793-797): 0.01 times the first two SVD score
  columns in the SVD branch, else 0.01 times the PCA transform.
- Random start (lines 798-801): standard normal times 1e-4.
- Neighbour pairs are sampled on the preprocessed data (line 1280).

The data are rebuilt from an integer recipe in both languages, so that fixtures
stay small; `checksum` guards the reconstruction.
"""

from importlib.metadata import version

import numpy as np
from pacmap import pacmap
from sklearn.decomposition import PCA

from _common import write
from pacmap_reference import exact_neighbor_pairs
from quality_data import NEIGHBORS, SEEDS, measure, summarise

packages = {
    name: version(name)
    for name in ["pacmap", "faiss-cpu", "numba", "numpy", "scikit-learn"]
}
MASK = 2**64 - 1


def splitmix64(x):
    x = (x + 0x9E3779B97F4A7C15) & MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK
    return x ^ (x >> 31)


def build(n, d, clusters, latent, amplitude, seed):
    def draw(tag, i, j, m):
        return splitmix64(seed + (tag << 40) + (i << 20) + j) % m

    loadings = [[draw(3, k, j, 7) - 3 for j in range(d)] for k in range(latent)]
    x = np.zeros((n, d))
    for i in range(n):
        scores = [
            (draw(1, i % clusters, k, 9) - 4) * 2 + (draw(2, i, k, 3) - 1)
            for k in range(latent)
        ]
        for j in range(d):
            signal = sum(s * loadings[k][j] for k, s in enumerate(scores))
            x[i, j] = float(signal) + amplitude * (draw(4, i, j, 2001) - 1000) / 1000.0
    return x


def svd_scores(x):
    """The reference's >100-feature reduction with an exact SVD in its place."""
    centred = x.astype(np.float32).astype(np.float64)
    centred -= centred.mean(0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    signs = np.sign(vt[np.arange(len(vt)), np.abs(vt).argmax(1)])
    return centred @ (vt * signs[:, None])[:100].T


def lists(pairs, n):
    pairs = np.asarray(pairs)
    return pairs[:, 1].reshape(n, -1).tolist()


CONFIGS = {
    "default": dict(apply_pca=True, init="pca"),
    "default_random_init": dict(apply_pca=True, init="random"),
    "no_pca": dict(apply_pca=False, init="pca"),
    "no_pca_random_init": dict(apply_pca=False, init="random"),
}

for name, d in [
    ("below_99", 99),
    ("at_100", 100),
    ("above_101", 101),
    ("far_above_300", 300),
]:
    recipe = dict(n=150, d=d, clusters=6, latent=8, amplitude=20, seed=20261202)
    x = build(**recipe)
    reference, pairs, reduced = {}, {}, d > 100
    for config, settings in CONFIGS.items():
        runs = []
        for seed in SEEDS:
            model = pacmap.PaCMAP(
                n_neighbors=10, random_state=seed, apply_pca=settings["apply_pca"]
            )
            y = model.fit_transform(x.astype(np.float32).copy(), init=settings["init"])
            runs.append(measure(x, y))
            if settings["init"] == "pca":
                pairs.setdefault(config, []).append(lists(model.pair_neighbors, len(x)))
            if config == "default" and seed == 0:
                example, example_measures = y, runs[0]
        reference[config] = summarise(runs)
    # With no random_state the reference seeds its SVD with 0.
    unseeded = pacmap.PaCMAP(n_neighbors=10)
    unseeded.fit(x.astype(np.float32).copy())
    exact = lists(exact_neighbor_pairs(svd_scores(x) if reduced else x, 10), len(x))

    def overlap(a, b):
        return float(
            np.mean([len(set(p) & set(q)) / len(p) for p, q in zip(a, b, strict=True)])
        )

    if reduced:
        start = 0.01 * svd_scores(x)[:, :2]
    else:
        scaled = x.astype(np.float32).astype(np.float64)
        scaled -= scaled.min()
        scaled /= scaled.max()
        scaled -= scaled.mean(0)
        start = 0.01 * PCA(n_components=2, svd_solver="full").fit_transform(scaled)
    write(
        f"pacmap_highdim/{name}.json",
        "pacmap_highdim.py",
        packages,
        {
            "recipe": recipe,
            "checksum": float(x.sum()),
            "first_row": x[0, :5].tolist(),
            "reduced": reduced,
            "neighbors": NEIGHBORS,
            # Neighbour lists per point, in the reference's order.
            "exact_default_neighbors": exact,
            "unseeded_default_neighbors": lists(unseeded.pair_neighbors, len(x)),
            "no_pca_neighbors": pairs["no_pca"][0],
            "default_overlap_with_exact_by_seed": [
                overlap(p, exact) for p in pairs["default"]
            ],
            # PCA start of the default configuration with an exact decomposition;
            # each column is determined up to sign.
            "exact_default_start": start.tolist(),
            "reference": reference,
            "example_embedding": example.astype(float).tolist(),
            "example_measures": example_measures,
        },
    )
    print(
        name,
        "overlap default-vs-exact",
        round(min(overlap(p, exact) for p in pairs["default"]), 4),
        "no_pca-vs-exact",
        round(overlap(pairs["no_pca"][0], exact), 4),
        {
            c: (
                round(r["trustworthiness"]["mean"], 4),
                round(r["preservation"]["mean"], 4),
            )
            for c, r in reference.items()
        },
    )
