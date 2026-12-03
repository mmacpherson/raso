"""PaCMAP golden fixtures from the reference pacmap package (Apache-2.0).

    uv run --no-project --python 3.12 --with scikit-learn==1.9.1 \
        --with scipy==1.18.1 --with numpy==2.5.5 --with pacmap==0.9.1 \
        --with faiss-cpu==1.16.0 --with numba==0.68.1 \
        python tests/fixtures/generate/pacmap_reference.py

(This file must not be named pacmap.py: it would shadow the package.)

The reference computes the loss and gradient in float32. It has no exact
neighbour backend, so neighbour pairs are recorded twice: from the reference's
own scaling and selection functions applied to exact nearest neighbours, and from
a default fit (faiss HNSW).
"""

from importlib.metadata import version

import numpy as np
from pacmap import pacmap
from scipy.spatial.distance import cdist

from _common import write
from quality_data import NEIGHBORS, SEEDS, datasets, measure, summarise

packages = {
    name: version(name)
    for name in ["pacmap", "faiss-cpu", "numba", "numpy", "scikit-learn"]
}


def schedule(num_iters):
    rows = []
    for itr in range(sum(num_iters) + 3):
        mid, near, far = pacmap.find_weight(1000.0, itr, num_iters=num_iters)
        rows.append([float(near), float(mid), float(far)])
    return {"num_iters": list(num_iters), "weights": rows}


def pair_values():
    out = []
    empty = np.empty((0, 2), dtype=np.int32)
    pair = np.array([[0, 1]], dtype=np.int32)
    # Separations that are exact in float32, as are their squares.
    separations = [
        0.0,
        2.0**-10,
        0.25,
        0.5,
        1.0,
        2.0,
        3.0,
        4.0,
        8.0,
        16.0,
        100.0,
        1024.0,
    ]
    for kind, slot in [("neighbor", 0), ("mid_near", 1), ("further", 2)]:
        for weight in [1.0, 3.0, 502.0, 1000.0]:
            for s in separations:
                y = np.array([[s, 0.0], [0.0, 0.0]], dtype=np.float32)
                pairs = [empty, empty, empty]
                pairs[slot] = pair
                weights = [np.float32(0)] * 3
                weights[slot] = np.float32(weight)
                grad = pacmap.pacmap_grad(y, *pairs, *weights)
                out.append(
                    {
                        "kind": kind,
                        "weight": weight,
                        "squared_distance": s * s,
                        "loss": float(grad[-1, 0]),
                        # Gradient at endpoint 0 divided by the separation.
                        "multiplier": float(grad[0, 0]) / s if s else None,
                    }
                )
    return out


def exact_neighbor_pairs(x, k):
    x = x.astype(np.float32)
    n = len(x)
    extra = min(k + 50, n - 1)
    d = cdist(x, x).astype(np.float32)
    np.fill_diagonal(d, np.inf)
    nbrs = np.argsort(d, axis=1, kind="stable")[:, :extra].astype(np.int32)
    knn = np.take_along_axis(d, nbrs, 1)
    sig = np.maximum(np.mean(knn[:, 3:6], axis=1), 1e-10).astype(np.float32)
    scaled = pacmap.scale_dist(knn, sig, nbrs)
    return pacmap.sample_neighbors_pair(x, scaled, nbrs, k)


def main():
    write(
        "pacmap/objective.json",
        "pacmap_reference.py",
        packages,
        {
            "schedules": [
                schedule(n)
                for n in [(100, 100, 250), (7, 3, 5), (0, 4, 4), (5, 0, 5), (4, 4, 0)]
            ],
            "pairs": pair_values(),
        },
    )

    def pair_cases():
        rng = np.random.default_rng(7)
        yield "gaussian", rng.normal(size=(80, 4)), 10
        scales = np.repeat([0.1, 1.0, 5.0], 40)[:, None]
        yield (
            "varying_density",
            rng.normal(size=(120, 3)) * scales
            + np.repeat([0.0, 4.0, 20.0], 40)[:, None],
            8,
        )
        yield "blobs", dict(datasets())["blobs"], 10
        # Few samples: the reference rebalances all three pair counts.
        yield "tiny", rng.normal(size=(20, 3)), 10

    for name, x, k in pair_cases():
        model = pacmap.PaCMAP(n_neighbors=k, random_state=0, apply_pca=False)
        model.fit(x.astype(np.float32).copy())
        write(
            f"pacmap/pairs_{name}.json",
            "pacmap_reference.py",
            packages,
            {
                "n_neighbors": k,
                "data": x.tolist(),
                "counts": [int(model.n_neighbors), int(model.n_MN), int(model.n_FP)],
                "exact_neighbors": exact_neighbor_pairs(
                    x, int(model.n_neighbors)
                ).tolist(),
                "default_fit_neighbors": np.asarray(model.pair_neighbors).tolist(),
            },
        )

    for name, x in datasets():
        reference = {}
        for init in ["pca", "random"]:
            runs = []
            for seed in SEEDS:
                model = pacmap.PaCMAP(n_neighbors=10, random_state=seed)
                y = model.fit_transform(x.astype(np.float32).copy(), init=init)
                runs.append(measure(x, y))
                if seed == 0 and init == "pca":
                    example, example_measures = y, runs[0]
            reference[init] = summarise(runs)
        write(
            f"quality/pacmap_{name}.json",
            "pacmap_reference.py",
            packages,
            {
                "neighbors": NEIGHBORS,
                "data": x.tolist(),
                "reference_pca_init": reference["pca"],
                "reference_random_init": reference["random"],
                "example_embedding": example.astype(float).tolist(),
                "example_measures": example_measures,
            },
        )


if __name__ == "__main__":
    main()
