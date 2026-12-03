"""Isomap golden fixtures from scikit-learn.

    uv run --no-project --python 3.12 --with scikit-learn==1.9.1 \
        --with scipy==1.18.1 --with numpy==2.5.5 \
        python tests/fixtures/generate/isomap.py

Then run julia/manifold/isomap.jl, which reads these inputs.
"""

import numpy as np
import sklearn
from sklearn.datasets import make_s_curve, make_swiss_roll
from sklearn.manifold import Isomap

from _common import write

packages = {"scikit-learn": sklearn.__version__, "numpy": np.__version__}


def cases():
    x, _ = make_swiss_roll(n_samples=48, noise=0.05, random_state=3)
    yield "swiss_roll", x[:40], x[40:], 8, 2
    x, _ = make_s_curve(n_samples=44, noise=0.02, random_state=4)
    yield "s_curve", x[:36], x[36:], 6, 3
    rng = np.random.default_rng(20261202)
    x = rng.normal(size=(36, 5))
    yield "gaussian", x[:30], x[30:], 5, 2
    # Every other point is a neighbour: geodesics are Euclidean distances.
    x = rng.normal(size=(20, 3))
    yield "complete_graph", x[:16], x[16:], 15, 2


for name, train, test, neighbors, k in cases():
    model = Isomap(
        n_neighbors=neighbors, n_components=k, eigen_solver="dense", path_method="FW"
    )
    scores = model.fit_transform(train)
    write(
        f"isomap/{name}.json",
        "isomap.py",
        packages,
        {
            "n_neighbors": neighbors,
            "n_components": k,
            "train": train.tolist(),
            "test": test.tolist(),
            "geodesics": model.dist_matrix_.tolist(),
            "eigenvalues": model.kernel_pca_.eigenvalues_.tolist(),
            "train_scores": scores.tolist(),
            "test_scores": model.transform(test).tolist(),
        },
    )

# What scikit-learn returns for a disconnected neighbour graph, which raso rejects.
line = np.array([0.0, 1, 2, 5, 6, 7])[:, None]
write(
    "isomap/sklearn_disconnected.json",
    "isomap.py",
    packages,
    {
        "data": line.tolist(),
        "n_neighbors": 2,
        "sklearn_embedding": Isomap(n_neighbors=2).fit_transform(line).tolist(),
    },
)

# Input of scikit-learn's test_transform: an S-curve and its noisy copy.
x, _ = make_s_curve(200, random_state=0)
noisy = x + 0.01 * np.random.RandomState(0).randn(*x.shape)
model = Isomap(n_neighbors=2, n_components=10)
embedded = model.fit_transform(x)
rms = float(np.sqrt(np.mean((embedded - model.transform(noisy)) ** 2)))
write(
    "isomap/sklearn_s_curve_input.json",
    "isomap.py",
    packages,
    {"data": np.round(x, 17).tolist(), "noisy": noisy.tolist(), "sklearn_rms": rms},
)
