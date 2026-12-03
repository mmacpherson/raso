"""Gaussian mixture golden fixtures from scikit-learn. Only cases whose optimum
is reached from any reasonable start: one component, or well-separated groups.

    uv run --no-project --python 3.12 --with scikit-learn==1.9.1 \
        --with scipy==1.18.1 --with numpy==2.5.5 --with pytest==9.0.2 \
        python tests/fixtures/generate/gmm.py

Also EM traces from fixed initial parameters, and the data and parameters of
scikit-learn's `RandomData` test helper for the ported cases.

Then run gmm.R, which reads these inputs.
"""

import warnings

import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture
from sklearn.mixture._gaussian_mixture import (
    _compute_precision_cholesky_from_precisions,
)
from sklearn.mixture.tests.test_gaussian_mixture import RandomData

from _common import write


def mixture(rng, sizes, means, scales):
    parts = [
        rng.normal(size=(n, len(m))) @ np.array(a) + m
        for n, m, a in zip(sizes, means, scales, strict=True)
    ]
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
    x = mixture(
        rng,
        [60, 50],
        [[0, 0, 0], [3.5, 1, 0]],
        [np.eye(3).tolist(), (0.8 * np.eye(3)).tolist()],
    )
    yield "overlapping", x, 2, 0.0
    x = mixture(
        rng, [25, 25], [[0, 0], [15, 15]], [np.eye(2).tolist(), np.eye(2).tolist()]
    )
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


def initial(x, k, covariance_type):
    """A deliberately rough start: equal weights, data rows as means, and the
    precision of the whole data for every component."""
    covariance = np.cov(x, rowvar=False, bias=True)
    precision = np.linalg.inv(covariance)
    precisions = {
        "full": np.array([precision] * k),
        "tied": precision,
        "diag": np.array([1 / np.diag(covariance)] * k),
        "spherical": np.full(k, 1 / np.diag(covariance).mean()),
    }[covariance_type]
    return np.full(k, 1 / k), x[:: len(x) // k][:k], precisions


def trace(x, k, covariance_type, max_iter, tol):
    weights, means, precisions = initial(x, k, covariance_type)
    model = GaussianMixture(
        n_components=k,
        covariance_type=covariance_type,
        reg_covar=0,
        tol=tol,
        max_iter=max_iter,
        weights_init=weights,
        means_init=means,
        precisions_init=precisions,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(x)
    return model


datasets = {name: (x, k) for name, x, k, _ in cases()}
for name in ["overlapping", "separated"]:
    x, k = datasets[name]
    runs = []
    for covariance_type in ["full", "diag", "spherical", "tied"]:
        weights, means, precisions = initial(x, k, covariance_type)
        # Responsibilities of the initial parameters, for mclust, which starts
        # from them.
        start = trace(x, k, covariance_type, 1, 0.0)
        start.weights_, start.means_ = weights, means
        start.precisions_cholesky_ = _compute_precision_cholesky_from_precisions(
            precisions, covariance_type, xp=np
        )
        states = []
        # The first three are also compared with mclust (two) and by position;
        # the rest vary where a tolerance or the iteration cap stops EM.
        for max_iter, tol in [
            (1, 0.0),
            (5, 0.0),
            (500, 1e-6),
            (500, 1e-2),
            (500, 1e-3),
            (500, 10.0),
            (3, 1e-6),
        ]:
            model = trace(x, k, covariance_type, max_iter, tol)
            states.append(
                {
                    "max_iter": max_iter,
                    "tol": tol,
                    "n_iter": model.n_iter_,
                    "converged": bool(model.converged_),
                    "weights": model.weights_.tolist(),
                    "means": model.means_.tolist(),
                    "covariances": model.covariances_.tolist(),
                    # scikit-learn's lower_bound_ is measured before the last M step.
                    "lower_bound": model.lower_bound_,
                    "score": model.score(x),
                }
            )
        runs.append(
            {
                "covariance_type": covariance_type,
                "weights_init": weights.tolist(),
                "means_init": means.tolist(),
                "precisions_init": precisions.tolist(),
                "initial_responsibilities": start.predict_proba(x).tolist(),
                "states": states,
            }
        )
    write(
        f"gmm/trace_{name}.json",
        "gmm.py",
        {"scikit-learn": sklearn.__version__, "numpy": np.__version__},
        {"n_components": k, "data": x.tolist(), "runs": runs},
    )

# scikit-learn's RandomData(RandomState(0)), the input of its predict and
# fit_predict cases.
random_data = RandomData(np.random.RandomState(0))
write(
    "gmm/sklearn_random_data_input.json",
    "gmm.py",
    {"scikit-learn": sklearn.__version__, "numpy": np.__version__},
    {
        "weights": random_data.weights.tolist(),
        "means": random_data.means.tolist(),
        "truth": random_data.Y.tolist(),
        "types": {
            kind: {
                "data": random_data.X[kind].tolist(),
                "precisions": random_data.precisions[kind].tolist(),
            }
            for kind in ["full", "diag", "spherical", "tied"]
        },
    },
)
