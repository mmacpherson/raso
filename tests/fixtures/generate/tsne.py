"""t-SNE golden fixtures: exact joint probabilities from scikit-learn's
internals and openTSNE, and embedding quality from scikit-learn exact t-SNE.

    uv run --no-project --python 3.12 --with scikit-learn==1.9.1 \
        --with scipy==1.18.1 --with numpy==2.5.5 --with openTSNE==1.0.4 \
        python tests/fixtures/generate/tsne.py

scikit-learn searches bandwidths in float32 to an entropy tolerance of 1e-5;
openTSNE works in float64 to 1e-8. openTSNE is given all n - 1 neighbours.
"""

import numpy as np
import openTSNE
import sklearn
from openTSNE.affinity import joint_probabilities_nn
from scipy.spatial.distance import squareform
from sklearn.datasets import make_blobs
from sklearn.manifold import TSNE
from sklearn.manifold._t_sne import _joint_probabilities
from sklearn.metrics import pairwise_distances
from threadpoolctl import threadpool_limits

from _common import write
from quality_data import NEIGHBORS, SEEDS, datasets, measure, summarise

packages = {
    "scikit-learn": sklearn.__version__,
    "openTSNE": openTSNE.__version__,
    "numpy": np.__version__,
}


def sklearn_p(distances, perplexity):
    return squareform(_joint_probabilities(distances.astype(np.float32), perplexity, 0))


def opentsne_p(distances, perplexity):
    n = len(distances)
    others = np.array([[j for j in range(n) if j != i] for i in range(n)])
    values = np.take_along_axis(distances, others, 1)
    return joint_probabilities_nn(others, values, [perplexity]).toarray()


def cases():
    rng = np.random.default_rng(20261202)
    x = rng.normal(size=(24, 5))
    yield "gaussian", x, [2.0, 5.0, 12.0], ["euclidean", "manhattan", "cosine"]
    yield "large_scale", x * 1e4, [5.0], ["euclidean"]
    # Eight copies of one row: more coincident neighbours than perplexity 3 allows.
    x = rng.normal(size=(20, 3))
    x[1:8] = x[0]
    x[10] = x[9]
    yield "duplicates", x, [3.0, 10.0], ["euclidean"]


def converged_p(distances, perplexity):
    """Independent solution: bisect each bandwidth far past any library's stop."""
    squared, n = distances**2, len(distances)
    conditional = np.zeros((n, n))
    for i in range(n):
        others = np.arange(n) != i
        d = squared[i, others] - squared[i, others].min()
        d /= d.max() or 1.0
        low, high = -80.0, 80.0
        for _ in range(300):
            middle = (low + high) / 2
            q = np.exp(-np.exp(middle) * d)
            q /= q.sum()
            entropy = -(q[q > 0] * np.log(q[q > 0])).sum()
            low, high = (
                (middle, high) if entropy > np.log(perplexity) else (low, middle)
            )
        conditional[i, others] = q
    p = conditional + conditional.T
    return p / p.sum()


def condensed(p):
    """P is symmetric with a zero diagonal: store the upper triangle by rows."""
    assert np.allclose(p, p.T, rtol=1e-6, atol=0)
    # Ten digits are far beyond any comparison tolerance and keep files small.
    return [float(f"{v:.10g}") for v in p[np.triu_indices(len(p), 1)]]


for name, x, perplexities, metrics in cases():
    for metric in metrics:
        d = pairwise_distances(x, metric=metric)
        np.fill_diagonal(d, 0)
        runs = [
            {
                "perplexity": perplexity,
                "sklearn": condensed(sklearn_p(d**2, perplexity)),
                "opentsne": condensed(opentsne_p(d, perplexity)),
                "converged": condensed(converged_p(d, perplexity)),
            }
            for perplexity in perplexities
        ]
        write(
            f"tsne/{name}_{metric}.json",
            "tsne.py",
            packages,
            {"metric": metric, "data": x.tolist(), "runs": runs},
        )

# Embedding quality, with raso's default optimiser settings and random start.
PERPLEXITY, RATE, ITERATIONS = 20.0, 200.0, 1000
for name, x in datasets():
    runs = []
    for seed in SEEDS:
        model = TSNE(
            method="exact",
            init="random",
            perplexity=PERPLEXITY,
            learning_rate=RATE,
            max_iter=ITERATIONS,
            early_exaggeration=12.0,
            random_state=seed,
        )
        y = model.fit_transform(x)
        runs.append({**measure(x, y), "kl_divergence": float(model.kl_divergence_)})
        if seed == 0:
            example = y
    write(
        f"quality/tsne_{name}.json",
        "tsne.py",
        packages,
        {
            "neighbors": NEIGHBORS,
            "perplexity": PERPLEXITY,
            "learning_rate": RATE,
            "iterations": ITERATIONS,
            "data": x.tolist(),
            "reference": summarise(runs),
            "example_embedding": example.tolist(),
            "example_measures": runs[0],
        },
    )

# Input of scikit-learn's test_optimization_minimizes_kl_divergence.
x, _ = make_blobs(n_features=3, random_state=np.random.RandomState(0))
# What upstream's own run reports there (default Barnes-Hut method). At 250
# iterations it is np.finfo(float).max, the value `error` starts with. One
# thread: the threaded gradient changes the eighth digit from run to run.
with threadpool_limits(limits=1):
    reported = {
        str(n): float(
            TSNE(
                n_components=2,
                init="random",
                perplexity=10,
                learning_rate=100.0,
                max_iter=n,
                random_state=0,
            )
            .fit(x)
            .kl_divergence_
        )
        for n in [250, 300, 350]
    }
write(
    "tsne/sklearn_blobs_input.json",
    "tsne.py",
    packages,
    {"data": x.tolist(), "sklearn_kl_divergence": reported},
)
