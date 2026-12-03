"""HDBSCAN golden fixtures from scikit-learn-contrib/hdbscan and scikit-learn.

Run from the repository root:

    uv run --no-project --python 3.12 --with scikit-learn==1.9.1 \
        --with scipy==1.18.1 --with numpy==2.5.5 --with hdbscan==0.8.44 \
        python tests/fixtures/generate/hdbscan_reference.py

Then run hdbscan.R, which reads these inputs. (This file must not be named
hdbscan.py: it would shadow the package.)

The two libraries count `min_samples` differently: hdbscan excludes the point
itself, scikit-learn includes it. Each run therefore records scikit-learn twice,
with the same number and with that number plus one.
"""

from importlib.metadata import version

import hdbscan
import numpy as np
import sklearn
from sklearn.cluster import HDBSCAN
from sklearn.datasets import make_blobs, make_moons

from _common import write

CITYBLOCK = {"euclidean": "euclidean", "manhattan": "manhattan"}


def setting(mcs, ms, method="eom", epsilon=0.0, single=False, metric="euclidean"):
    return dict(
        min_cluster_size=mcs,
        min_samples=ms,
        method=method,
        epsilon=epsilon,
        allow_single_cluster=single,
        metric=metric,
    )


# min_samples = min_cluster_size - 1 is the form R's single minPts can express.
GENERAL = [
    setting(5, 5),
    setting(5, 4),
    setting(8, 7),
    setting(5, 2),
    setting(5, 4, method="leaf"),
    setting(5, 4, metric="manhattan"),
    setting(5, 4, single=True),
]


def cases():
    x, _ = make_blobs(n_samples=60, centers=[[0, 0], [6, 0], [3, 6]], cluster_std=0.6, random_state=2)
    noise = np.random.default_rng(1).uniform(-3, 9, size=(8, 2))
    yield "blobs", np.vstack([x, noise]), GENERAL
    x, _ = make_moons(n_samples=60, noise=0.07, random_state=4)
    yield "moons", x, GENERAL
    # Two tight pairs of sub-clusters far apart: EOM, leaf and epsilon differ.
    rng = np.random.default_rng(11)
    centers = [(0, 0), (1.2, 0), (10, 10), (11.2, 10)]
    x = np.vstack([c + rng.normal(scale=0.18, size=(16, 2)) for c in centers])
    yield "nested", x, GENERAL + [
        setting(5, 4, epsilon=0.5),
        setting(5, 4, epsilon=2.0),
        setting(5, 4, method="leaf", epsilon=2.0),
        setting(5, 4, epsilon=50.0, single=True),
    ]
    x = np.random.default_rng(0).uniform(size=(70, 2))
    yield "uniform", x, [
        setting(5, 4),
        setting(5, 4, single=True),
        setting(5, 4, single=True, epsilon=0.18),
        setting(5, 4, method="leaf", single=True),
    ]
    rng = np.random.default_rng(5)
    base = np.vstack([rng.normal(scale=0.4, size=(14, 2)), rng.normal(scale=0.4, size=(14, 2)) + 6])
    x = np.vstack([base, np.tile(base[0], (7, 1)), np.tile(base[20], (3, 1)), [[3.0, 3.0]]])
    yield "duplicates", x, [setting(5, 5), setting(5, 4), setting(5, 2), setting(3, 2)]


def record(labels, probabilities, persistence=None):
    result = {"labels": labels.tolist(), "probabilities": probabilities.tolist()}
    if persistence is not None:
        result["persistence"] = persistence.tolist()
    return result


for name, x, settings in cases():
    runs = []
    for s in settings:
        common = dict(
            min_cluster_size=s["min_cluster_size"],
            cluster_selection_method=s["method"],
            cluster_selection_epsilon=float(s["epsilon"]),
            allow_single_cluster=s["allow_single_cluster"],
            metric=CITYBLOCK[s["metric"]],
        )
        contrib = hdbscan.HDBSCAN(
            min_samples=s["min_samples"], algorithm="generic", approx_min_span_tree=False, **common
        ).fit(x)
        references = {"hdbscan": record(contrib.labels_, contrib.probabilities_, contrib.cluster_persistence_)}
        for key, ms in [("sklearn_same", s["min_samples"]), ("sklearn_plus_one", s["min_samples"] + 1)]:
            try:
                model = HDBSCAN(min_samples=ms, algorithm="brute", copy=True, **common).fit(x)
                references[key] = record(model.labels_, model.probabilities_)
            except TypeError as error:
                # scikit-learn 1.9.1 raises from epsilon_search on some inputs.
                references[key] = {"error": f"TypeError: {error}"}
        runs.append({**s, "references": references})
    write(
        f"hdbscan/{name}.json",
        "hdbscan_reference.py",
        {"hdbscan": version("hdbscan"), "scikit-learn": sklearn.__version__, "numpy": np.__version__},
        {"data": x.tolist(), "runs": runs},
    )

# Inputs of ported upstream tests. hdbscan and scikit-learn share the first one.
from sklearn.preprocessing import StandardScaler
from sklearn.utils import shuffle

x, y = make_blobs(n_samples=200, random_state=10)
x, y = shuffle(x, y, random_state=7)
x = StandardScaler().fit_transform(x)
packages = {"scikit-learn": sklearn.__version__, "numpy": np.__version__}
write("hdbscan/upstream_blobs_input.json", "hdbscan_reference.py", packages, {"data": x.tolist(), "truth": y.tolist()})
x, y = make_blobs(
    n_samples=750,
    centers=[[-0.85, -0.85], [-0.85, 0.85], [3, 3], [3, -3]],
    cluster_std=[0.2, 0.35, 1.35, 1.35],
    random_state=0,
)
write("hdbscan/sklearn_difficult_input.json", "hdbscan_reference.py", packages, {"data": x.tolist()})
np.random.seed(0)
write(
    "hdbscan/uniform_square_input.json",
    "hdbscan_reference.py",
    packages,
    {"data": np.random.rand(150, 2).tolist()},
)
