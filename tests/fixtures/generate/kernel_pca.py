"""Kernel PCA golden fixtures from scikit-learn KernelPCA (dense solver).

    uv run --no-project --python 3.12 --with scikit-learn==1.9.1 \
        --with scipy==1.18.1 --with numpy==2.5.5 \
        python tests/fixtures/generate/kernel_pca.py

Then run julia/kernel_pca.jl, which reads these inputs.
"""

import numpy as np
import sklearn
from sklearn.decomposition import KernelPCA

from _common import write


def cases():
    rng = np.random.default_rng(20261202)
    x = rng.normal(size=(22, 5))
    yield "rbf", x[:18], x[18:], 4, dict(kernel="rbf", gamma=0.25)
    # Nearly constant Gram matrix.
    yield "rbf_flat", x[:18], x[18:], 3, dict(kernel="rbf", gamma=1e-3)
    yield (
        "poly2",
        x[:18],
        x[18:],
        4,
        dict(kernel="poly", gamma=0.5, degree=2, coef0=1.0),
    )
    yield (
        "poly3",
        x[:18],
        x[18:],
        4,
        dict(kernel="poly", gamma=0.3, degree=3, coef0=0.0),
    )
    yield "cosine", x[:18] + 1.0, x[18:] + 1.0, 4, dict(kernel="cosine")


for name, train, test, k, kernel in cases():
    model = KernelPCA(n_components=k, eigen_solver="dense", **kernel)
    scores = model.fit_transform(train)
    write(
        f"kernel_pca/{name}.json",
        "kernel_pca.py",
        {"scikit-learn": sklearn.__version__, "numpy": np.__version__},
        {
            "n_components": k,
            **kernel,
            "train": train.tolist(),
            "test": test.tolist(),
            "eigenvalues": model.eigenvalues_.tolist(),
            "train_scores": scores.tolist(),
            "test_scores": model.transform(test).tolist(),
        },
    )
