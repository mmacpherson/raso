"""PCA golden fixtures from scikit-learn (full SVD solver).

Run from the repository root:

    uv run --no-project --python 3.12 --with scikit-learn==1.9.1 \
        --with scipy==1.18.1 --with numpy==2.5.5 \
        python tests/fixtures/generate/pca.py

Then run tests/fixtures/generate/pca.R, which reads these inputs.
"""

import numpy as np
import sklearn
from sklearn.decomposition import PCA

from _common import write


def cases():
    rng = np.random.default_rng(20261202)
    mix = rng.normal(size=(5, 5))
    x = rng.normal(size=(36, 5)) @ mix
    yield "tall", x[:30], x[30:], 5
    x = rng.normal(size=(11, 15))
    yield "wide", x[:8], x[8:], 8
    x = rng.normal(size=(24, 3)) @ rng.normal(size=(3, 6)) + rng.normal(size=6)
    yield "rank_deficient", x[:20], x[20:], 6
    x = rng.normal(size=(30, 4)) * np.array([1e3, 1.0, 1e-1, 1e-3])
    yield "anisotropic", x[:25], x[25:], 4
    x = rng.normal(size=(24, 4)) @ rng.normal(size=(4, 4)) + 1e8
    yield "large_offset", x[:20], x[20:], 4
    x = rng.normal(size=(30, 6)) @ rng.normal(size=(6, 6))
    yield "truncated", x[:25], x[25:], 2


for name, train, test, k in cases():
    model = PCA(n_components=k, svd_solver="full").fit(train)
    write(
        f"pca/{name}.json",
        "pca.py",
        {"scikit-learn": sklearn.__version__, "numpy": np.__version__},
        {
            "n_components": k,
            "train": train.tolist(),
            "test": test.tolist(),
            "mean": model.mean_.tolist(),
            "components": model.components_.tolist(),
            "explained_variance": model.explained_variance_.tolist(),
            "explained_variance_ratio": model.explained_variance_ratio_.tolist(),
            "train_scores": model.transform(train).tolist(),
            "test_scores": model.transform(test).tolist(),
        },
    )


# Input of scikit-learn's test_pca_inverse, whose tolerance holds for this
# particular draw only: the discarded component is of order 1e-5.
rng = np.random.RandomState(0)
x = rng.randn(50, 3)
x[:, 1] *= 0.00001
x += [5, 4, 3]
reconstructed = PCA(n_components=2, svd_solver="full").fit(x)
write(
    "pca/sklearn_inverse_input.json",
    "pca.py",
    {"scikit-learn": sklearn.__version__, "numpy": np.__version__},
    {
        "data": x.tolist(),
        "reconstruction": reconstructed.inverse_transform(
            reconstructed.transform(x)
        ).tolist(),
    },
)
