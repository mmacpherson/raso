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

import json
from importlib.metadata import version

import hdbscan
import numpy as np
import sklearn
from hdbscan._hdbscan_linkage import label
from hdbscan._hdbscan_tree import compute_stability, condense_tree, get_clusters
from sklearn.cluster import HDBSCAN
from sklearn.datasets import make_blobs, make_moons
from sklearn.preprocessing import StandardScaler
from sklearn.utils import shuffle

from _common import FIXTURES, write
from hdbscan_definitional import (
    check_without_ties,
    hdbscan_star,
    mutual_reachability,
    partition,
)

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
    x, _ = make_blobs(
        n_samples=60, centers=[[0, 0], [6, 0], [3, 6]], cluster_std=0.6, random_state=2
    )
    noise = np.random.default_rng(1).uniform(-3, 9, size=(8, 2))
    yield "blobs", np.vstack([x, noise]), GENERAL
    x, _ = make_moons(n_samples=60, noise=0.07, random_state=4)
    yield "moons", x, GENERAL
    # Two tight pairs of sub-clusters far apart: EOM, leaf and epsilon differ.
    rng = np.random.default_rng(11)
    centers = [(0, 0), (1.2, 0), (10, 10), (11.2, 10)]
    x = np.vstack([c + rng.normal(scale=0.18, size=(16, 2)) for c in centers])
    yield (
        "nested",
        x,
        [
            *GENERAL,
            setting(5, 4, epsilon=0.5),
            setting(5, 4, epsilon=2.0),
            setting(5, 4, method="leaf", epsilon=2.0),
            setting(5, 4, epsilon=50.0, single=True),
        ],
    )
    x = np.random.default_rng(0).uniform(size=(70, 2))
    yield (
        "uniform",
        x,
        [
            setting(5, 4),
            setting(5, 4, single=True),
            setting(5, 4, single=True, epsilon=0.18),
            setting(5, 4, method="leaf", single=True),
        ],
    )
    rng = np.random.default_rng(5)
    base = np.vstack(
        [rng.normal(scale=0.4, size=(14, 2)), rng.normal(scale=0.4, size=(14, 2)) + 6]
    )
    x = np.vstack(
        [base, np.tile(base[0], (7, 1)), np.tile(base[20], (3, 1)), [[3.0, 3.0]]]
    )
    yield "duplicates", x, [setting(5, 5), setting(5, 4), setting(5, 2), setting(3, 2)]


def own_persistence(model):
    """Persistence of each selected cluster from its own (not propagated) stability:
    stability / (size * largest lambda), on hdbscan's condensed tree."""
    tree = model.condensed_tree_._raw_tree
    stability = compute_stability(tree)
    parent = {int(r["child"]): int(r["parent"]) for r in tree}

    def ancestors(node):
        chain = []
        while node in parent:
            node = parent[node]
            chain.append(node)
        return chain

    out = []
    for cluster_label in range(model.labels_.max() + 1):
        points = np.flatnonzero(model.labels_ == cluster_label)
        common = set.intersection(*(set(ancestors(int(i))) for i in points))
        cluster = max(common)  # ids grow downwards, so this is the deepest
        out.append(float(stability[cluster] / (len(points) * tree["lambda_val"].max())))
    return out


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
            min_samples=s["min_samples"],
            algorithm="generic",
            approx_min_span_tree=False,
            **common,
        ).fit(x)
        references = {
            "hdbscan": record(
                contrib.labels_, contrib.probabilities_, contrib.cluster_persistence_
            )
        }
        for key, ms in [
            ("sklearn_same", s["min_samples"]),
            ("sklearn_plus_one", s["min_samples"] + 1),
        ]:
            try:
                model = HDBSCAN(
                    min_samples=ms, algorithm="brute", copy=True, **common
                ).fit(x)
                references[key] = record(model.labels_, model.probabilities_)
            except TypeError as error:
                # scikit-learn 1.9.1 raises from epsilon_search on some inputs.
                references[key] = {"error": f"TypeError: {error}"}
        run = {**s, "references": references}
        if s["epsilon"] > 0:
            run["own_persistence"] = own_persistence(contrib)
        if not s["epsilon"] and not s["allow_single_cluster"]:
            run["definitional"] = hdbscan_star(
                x, s["min_samples"], s["min_cluster_size"], s["metric"], s["method"]
            ).tolist()
        runs.append(run)
    print(
        "tie-free checks",
        check_without_ties(x, [r for r in runs if "definitional" in r]),
    )
    write(
        f"hdbscan/{name}.json",
        "hdbscan_reference.py",
        {
            "hdbscan": version("hdbscan"),
            "scikit-learn": sklearn.__version__,
            "numpy": np.__version__,
        },
        {"data": x.tolist(), "runs": runs},
    )

# Inputs of ported upstream tests. hdbscan and scikit-learn share the first one.
x, y = make_blobs(n_samples=200, random_state=10)
x, y = shuffle(x, y, random_state=7)
x = StandardScaler().fit_transform(x)
packages = {"scikit-learn": sklearn.__version__, "numpy": np.__version__}
# What hdbscan does with the inputs of two ported cases that raso treats differently.
missing = x.copy()
missing[0] = [np.nan, 1]
missing[5] = [np.nan, np.nan]
with_missing = hdbscan.HDBSCAN().fit(missing)
oversized = hdbscan.HDBSCAN(
    min_samples=len(x) + 1, algorithm="generic", approx_min_span_tree=False
).fit(x)
write(
    "hdbscan/upstream_blobs_input.json",
    "hdbscan_reference.py",
    {**packages, "hdbscan": version("hdbscan")},
    {
        "data": x.tolist(),
        "truth": y.tolist(),
        "hdbscan_missing_rows": record(
            with_missing.labels_, with_missing.probabilities_
        ),
        "hdbscan_oversized_min_samples": record(
            oversized.labels_, oversized.probabilities_
        ),
    },
)
x, y = make_blobs(
    n_samples=750,
    centers=[[-0.85, -0.85], [-0.85, 0.85], [3, 3], [3, -3]],
    cluster_std=[0.2, 0.35, 1.35, 1.35],
    random_state=0,
)
write(
    "hdbscan/sklearn_difficult_input.json",
    "hdbscan_reference.py",
    packages,
    {"data": x.tolist()},
)
np.random.seed(0)
write(
    "hdbscan/uniform_square_input.json",
    "hdbscan_reference.py",
    packages,
    {"data": np.random.rand(150, 2).tolist()},
)


# Runs where tied mutual-reachability distances make raso differ from hdbscan.
TIE_RUNS = [
    ("moons", 0),
    ("moons", 4),
    ("moons", 5),
    ("uniform", 0),
    ("uniform", 3),
    ("duplicates", 0),
    ("duplicates", 1),
    ("duplicates", 2),
    ("nested", 3),
]


def raso_spanning_tree(x, ms, metric):
    """raso's documented tie order, written out independently of its code: Prim
    from point 0; among equally near points the lowest index joins first; a
    point's parent changes only for a strictly shorter edge; edges are then
    sorted by weight, equal weights keeping the order in which they joined."""
    m, _ = mutual_reachability(x, ms, metric)
    n = len(x)
    outside = list(range(1, n))
    nearest, parent = m[0].copy(), [0] * n
    edges = []
    while outside:
        j = min(outside, key=lambda i: (nearest[i], i))
        outside.remove(j)
        edges.append((parent[j], j, nearest[j]))
        for i in outside:
            if m[j, i] < nearest[i]:
                nearest[i], parent[i] = m[j, i], j
    return np.array(sorted(edges, key=lambda e: e[2]), dtype=float)


def on_raso_tree():
    """hdbscan's own linkage, condensing and extraction, run on raso's tree."""
    records = []
    for name, i in TIE_RUNS:
        fixture = json.loads((FIXTURES / f"hdbscan/{name}.json").read_text())
        x, run = np.array(fixture["data"]), fixture["runs"][i]
        edges = raso_spanning_tree(x, run["min_samples"], run["metric"])
        reference = hdbscan.HDBSCAN(
            min_cluster_size=run["min_cluster_size"],
            min_samples=run["min_samples"],
            metric=CITYBLOCK[run["metric"]],
            algorithm="generic",
            approx_min_span_tree=False,
            gen_min_span_tree=True,
        ).fit(x)
        theirs = np.sort(reference.minimum_spanning_tree_.to_numpy()[:, 2])
        # A different tree, but a minimum one: the same weights.
        np.testing.assert_allclose(edges[:, 2], theirs, rtol=1e-12, atol=1e-12)
        tree = condense_tree(label(edges), run["min_cluster_size"])
        labels, probabilities, persistence = get_clusters(
            tree,
            compute_stability(tree),
            run["method"],
            run["allow_single_cluster"],
            False,
            float(run["epsilon"]),
            0,
            float("inf"),
        )
        records.append(
            {
                "dataset": name,
                "run": i,
                **record(labels, probabilities, np.asarray(persistence)),
            }
        )
    write(
        "hdbscan/on_raso_tree.json",
        "hdbscan_reference.py",
        {"hdbscan": version("hdbscan"), "numpy": np.__version__},
        {"runs": records},
    )
    return {(r["dataset"], r["run"]): r["labels"] for r in records}


def agreement(raso_labels):
    """How often hdbscan, and hdbscan on raso's tree for the tie-order runs,
    equal the definition. Elsewhere raso's labels are hdbscan's."""
    totals = {who: {"equal": 0, "extra_noise": 0} for who in ["hdbscan", "raso"]}
    compared = 0
    for name in ["blobs", "moons", "nested", "uniform", "duplicates"]:
        fixture = json.loads((FIXTURES / f"hdbscan/{name}.json").read_text())
        for i, run in enumerate(fixture["runs"]):
            if "definitional" not in run:
                continue
            compared += 1
            theirs = run["references"]["hdbscan"]["labels"]
            for who, labels in [
                ("hdbscan", theirs),
                ("raso", raso_labels.get((name, i), theirs)),
            ]:
                totals[who]["equal"] += partition(labels) == partition(
                    run["definitional"]
                )
                # Runs calling noise a point that the definition clusters.
                totals[who]["extra_noise"] += any(
                    a < 0 <= d for a, d in zip(labels, run["definitional"], strict=True)
                )
    write(
        "hdbscan/definition_agreement.json",
        "hdbscan_reference.py",
        {"hdbscan": version("hdbscan")},
        {"runs": compared, **totals},
    )


agreement(on_raso_tree())


# Cases where the order of two tied edges inside a cluster, not a selection rule,
# separates raso from hdbscan.
TIE_ORDER_CASES = {"tie_inner", "tie_inner_without_single"}


def selection_cases():
    """Small integer line data (as (x, 0) rows) on which cluster selection turns
    on a boundary: exact stability ties, where the definition keeps the parent,
    and the cases where raso keeps its own result."""
    near = 1 - 1e-9
    tie = dict(min_cluster_size=2, single=True)
    leaf = dict(min_cluster_size=3, method="leaf", single=True)
    eom = dict(min_cluster_size=3, single=True)
    born = dict(min_cluster_size=2, method="leaf", single=True)
    cases = {
        # Distances are powers of two, so every stability here is exact.
        "tie_root": ([0, 1, 2, 4, 5], tie),
        "tie_root_mcs3": ([0, 1, 2, 4, 5, 6], eom),
        "tie_inner": ([0, 1, 3, 5, 9, 10], tie),
        "tie_inner_without_single": ([0, 1, 3, 5, 9, 10], dict(min_cluster_size=2)),
        "tie_inner_mcs3": ([0, 2, 4, 8, 10, 11, 13, 14, 15], eom),
        "tie_inner_mcs3_without_single": (
            [0, 2, 4, 8, 10, 11, 13, 14, 15],
            dict(min_cluster_size=3),
        ),
        "near_tie": ([0, 1, 2, 4, 4 + near, 4 + 2 * near], tie),
        "leaf_without_children": ([0, 1, 2, 4, 5], leaf),
        "eom_on_the_same_tree": ([0, 1, 2, 4, 5], eom),
        "fewer_points_than_a_cluster": (
            [0, 1, 2, 4, 5],
            dict(min_cluster_size=6, single=True),
        ),
        "epsilon_at_a_birth": ([0, 1, 3, 4, 10, 11], dict(born, epsilon=6.0)),
        "epsilon_past_a_birth": ([0, 1, 3, 4, 10, 11], dict(born, epsilon=6.0000001)),
        "epsilon_leaves_a_cluster_empty": ([0, 1, 2, 4, 5], dict(eom, epsilon=0.1)),
    }
    records = []
    for name, (line, settings) in cases.items():
        s = dict(
            method="eom", epsilon=0.0, single=False, metric="euclidean", min_samples=1
        )
        s.update(settings)
        x = np.column_stack([np.array(line, float), np.zeros(len(line))])
        model = hdbscan.HDBSCAN(
            min_cluster_size=s["min_cluster_size"],
            min_samples=s["min_samples"],
            cluster_selection_method=s["method"],
            cluster_selection_epsilon=s["epsilon"],
            allow_single_cluster=s["single"],
            algorithm="generic",
            approx_min_span_tree=False,
        ).fit(x)
        extra = {}
        if name in TIE_ORDER_CASES:
            edges = raso_spanning_tree(x, s["min_samples"], s["metric"])
            tree = condense_tree(label(edges), s["min_cluster_size"])
            labels, probabilities, persistence = get_clusters(
                tree,
                compute_stability(tree),
                s["method"],
                s["single"],
                False,
                float(s["epsilon"]),
                0,
                float("inf"),
            )
            extra["hdbscan_on_raso_tree"] = record(
                labels, probabilities, np.asarray(persistence)
            )
        records.append(
            {
                **extra,
                "name": name,
                "data": x.tolist(),
                "min_cluster_size": s["min_cluster_size"],
                "min_samples": s["min_samples"],
                "method": s["method"],
                "epsilon": s["epsilon"],
                "allow_single_cluster": s["single"],
                "metric": s["metric"],
                "hdbscan": record(
                    model.labels_, model.probabilities_, model.cluster_persistence_
                ),
            }
        )
    write(
        "hdbscan/selection.json",
        "hdbscan_reference.py",
        {"hdbscan": version("hdbscan"), "numpy": np.__version__},
        {"cases": records},
    )


selection_cases()
