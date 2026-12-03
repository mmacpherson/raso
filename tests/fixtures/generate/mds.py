"""Classical MDS golden fixtures from scikit-learn ClassicalMDS.

    uv run --no-project --python 3.12 --with scikit-learn==1.9.1 \
        --with scipy==1.18.1 --with numpy==2.5.5 \
        python tests/fixtures/generate/mds.py

Then run mds.R and julia/mds.jl, which read these inputs.
"""

import numpy as np
import sklearn
from scipy.spatial.distance import pdist, squareform
from sklearn.manifold import ClassicalMDS

from _common import write


def cases():
    rng = np.random.default_rng(20261202)
    x = rng.normal(size=(18, 4)) @ rng.normal(size=(4, 4))
    yield "euclidean", squareform(pdist(x)), x, 3
    x = rng.normal(size=(14, 2)) @ rng.normal(size=(2, 5))
    yield "rank_two", squareform(pdist(x)), x, 4
    # City-block distances are not Euclidean: some eigenvalues are negative.
    x = rng.normal(size=(15, 3))
    yield "cityblock", squareform(pdist(x, "cityblock")), None, 3
    x = rng.normal(size=(12, 3)) * 1e5
    yield "large_scale", squareform(pdist(x)), x, 3


for name, distances, points, k in cases():
    model = ClassicalMDS(n_components=k, metric="precomputed")
    embedding = model.fit_transform(distances)
    # Directions with a non-positive eigenvalue are NaN or noise in sklearn.
    valid = model.eigenvalues_ > 1e-10 * model.eigenvalues_[0]
    write(
        f"mds/{name}.json",
        "mds.py",
        {"scikit-learn": sklearn.__version__, "numpy": np.__version__},
        {
            "n_components": k,
            "distances": distances.tolist(),
            "points": None if points is None else points.tolist(),
            "eigenvalues": model.eigenvalues_.tolist(),
            "embedding": np.where(valid, np.nan_to_num(embedding), 0.0).tolist(),
        },
    )
