"""PPCA golden fixtures: the Tipping & Bishop (1999) closed-form maximum
likelihood solution, evaluated with NumPy, alongside scikit-learn's PCA noise
variance and covariance (which use the divisor n - 1).

    uv run --no-project --python 3.12 --with scikit-learn==1.9.1 \
        --with scipy==1.18.1 --with numpy==2.5.5 \
        python tests/fixtures/generate/ppca.py

Then run julia/ppca.jl, which reads these inputs. Only rotation-invariant
quantities are stored: noise variance, model covariance W W' + noise I, and for
the first rows the two images of their posterior latent means: the optimal
reconstruction (Tipping & Bishop section 3.4: projection on the principal
subspace) and the generative mean W z + mean, which in principal coordinates
shrinks component i by 1 - noise / lambda_i.
"""

import numpy as np
import sklearn
from scipy.stats import multivariate_normal
from sklearn.decomposition import PCA

from _common import write


def cases():
    rng = np.random.default_rng(20261202)
    for name, n, d, k, noise in [
        ("tall", 60, 5, 2, 0.3),
        ("wider", 40, 8, 3, 0.5),
        ("one_factor", 200, 4, 1, 1.0),
    ]:
        w = rng.normal(size=(k, d)) * np.arange(k + 2, 2, -1)[:, None] / 2
        x = (
            rng.normal(size=(n, k)) @ w
            + noise * rng.normal(size=(n, d))
            + rng.normal(size=d) * 3
        )
        yield name, x, k


ROWS = 6

for name, x, k in cases():
    mean = x.mean(0)
    values, vectors = np.linalg.eigh(np.cov(x, rowvar=False, bias=True))
    values, vectors = values[::-1], vectors[:, ::-1]
    sigma2 = values[k:].mean()
    covariance = (vectors[:, :k] * (values[:k] - sigma2)) @ vectors[
        :, :k
    ].T + sigma2 * np.eye(x.shape[1])
    model = PCA(n_components=k, svd_solver="full").fit(x)
    principal = vectors[:, :k]
    coordinates = (x[:ROWS] - mean) @ principal
    write(
        f"ppca/{name}.json",
        "ppca.py",
        {"numpy": np.__version__, "scikit-learn": sklearn.__version__},
        {
            "n_components": k,
            "data": x.tolist(),
            "mean": mean.tolist(),
            "maximum_likelihood": {
                "noise_variance": sigma2,
                "covariance": covariance.tolist(),
                "log_likelihood": multivariate_normal(mean, covariance).logpdf(x).sum(),
                "reconstruction": (mean + coordinates @ principal.T).tolist(),
                "observation_mean": (
                    mean + coordinates * (1 - sigma2 / values[:k]) @ principal.T
                ).tolist(),
            },
            "sklearn": {
                "noise_variance": model.noise_variance_,
                "covariance": model.get_covariance().tolist(),
            },
        },
    )
