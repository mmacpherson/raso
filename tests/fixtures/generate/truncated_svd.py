"""Truncated SVD golden fixtures from scikit-learn TruncatedSVD (ARPACK).

    uv run --no-project --python 3.12 --with scikit-learn==1.9.1 \
        --with scipy==1.18.1 --with numpy==2.5.5 \
        python tests/fixtures/generate/truncated_svd.py

Then run truncated_svd.R, which reads these inputs.
"""

import numpy as np
import sklearn
from sklearn.decomposition import TruncatedSVD
from sklearn.utils import check_random_state
from sklearn.utils.fixes import _sparse_random_array

from _common import write

packages = {"scikit-learn": sklearn.__version__, "numpy": np.__version__}


def cases():
    rng = np.random.default_rng(20261202)
    x = rng.normal(size=(34, 6)) @ rng.normal(size=(6, 6))
    yield "tall", x[:28], x[28:], 4
    x = rng.normal(size=(12, 16))
    yield "wide", x[:9], x[9:], 5
    # A large common offset: the first axis is the offset, not the variation.
    x = rng.normal(size=(26, 5)) + 50.0
    yield "offset", x[:20], x[20:], 3
    x = rng.poisson(0.6, size=(30, 8)).astype(float)
    yield "counts", x[:24], x[24:], 4


for name, train, test, k in cases():
    model = TruncatedSVD(n_components=k, algorithm="arpack", random_state=0).fit(train)
    write(
        f"truncated_svd/{name}.json",
        "truncated_svd.py",
        packages,
        {
            "n_components": k,
            "train": train.tolist(),
            "test": test.tolist(),
            "components": model.components_.tolist(),
            "singular_values": model.singular_values_.tolist(),
            "explained_variance": model.explained_variance_.tolist(),
            "explained_variance_ratio": model.explained_variance_ratio_.tolist(),
            "train_scores": model.transform(train).tolist(),
            "test_scores": model.transform(test).tolist(),
        },
    )

# Input of the ported scikit-learn tests (the X_sparse fixture), as triplets.
x = _sparse_random_array(
    (60, 55), density=0.2, format="csr", rng=check_random_state(42)
)
x.data[:] = 1 + np.log(x.data)
c = x.tocoo()
write(
    "truncated_svd/sklearn_sparse_input.json",
    "truncated_svd.py",
    packages,
    {
        "shape": list(x.shape),
        "rows": c.row.tolist(),
        "cols": c.col.tolist(),
        "values": c.data.tolist(),
    },
)
