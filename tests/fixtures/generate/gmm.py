"""Gaussian mixture golden fixtures from scikit-learn. Only cases whose optimum
is reached from any reasonable start: one component, or well-separated groups.

    uv run --no-project --python 3.12 --with scikit-learn==1.9.1 \
        --with scipy==1.18.1 --with numpy==2.5.5 \
        python tests/fixtures/generate/gmm.py

Then run gmm.R, which reads these inputs. raso offers no initial-parameter
setters, so fixed-initialisation traces are not generated.
"""

import numpy as np
import sklearn
from sklearn.mixture import GaussianMixture

from _common import write


def mixture(rng, sizes, means, scales):
    parts = [rng.normal(size=(n, len(m))) @ np.array(a) + m for n, m, a in zip(sizes, means, scales)]
    return np.vstack(parts)


def cases():
    rng = np.random.default_rng(20261202)
    x = mixture(rng, [30], [[2, -1, 4]], [[[1, 0.5, 0], [0, 1, 0.3], [0, 0, 0.5]]])
    yield "single_component", x, 1, 0.0
    x = mixture(
        rng,
        [40, 30, 20],
        [[0, 0], [12, 1], [4, 14]],
        [[[1, 0.6], [0, 0.5]], [[0.5, 0], [-0.4, 1.2]], [[1.5, 0], [0, 0.4]]],
    )
    yield "separated", x, 3, 0.0
    # Overlapping enough that responsibilities are fractional.
    x = mixture(rng, [60, 50], [[0, 0, 0], [3.5, 1, 0]], [np.eye(3).tolist(), (0.8 * np.eye(3)).tolist()])
    yield "overlapping", x, 2, 0.0
    x = mixture(rng, [25, 25], [[0, 0], [15, 15]], [np.eye(2).tolist(), np.eye(2).tolist()])
    yield "regularised", x, 2, 0.25


for name, x, k, reg in cases():
    runs = []
    for covariance_type in ["full", "diag", "spherical", "tied"]:
        model = GaussianMixture(
            n_components=k,
            covariance_type=covariance_type,
            reg_covar=reg,
            tol=1e-14,
            max_iter=5000,
            n_init=10,
            random_state=0,
        ).fit(x)
        assert model.converged_
        runs.append(
            {
                "covariance_type": covariance_type,
                "weights": model.weights_.tolist(),
                "means": model.means_.tolist(),
                "covariances": model.covariances_.tolist(),
                "responsibilities": model.predict_proba(x).tolist(),
                "log_likelihood": model.score_samples(x).sum(),
                "aic": model.aic(x),
                "bic": model.bic(x),
            }
        )
    write(
        f"gmm/{name}.json",
        "gmm.py",
        {"scikit-learn": sklearn.__version__, "numpy": np.__version__},
        {"n_components": k, "reg_covar": reg, "data": x.tolist(), "runs": runs},
    )
