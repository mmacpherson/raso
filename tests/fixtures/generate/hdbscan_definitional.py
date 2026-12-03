"""HDBSCAN* written from its definitions, with no spanning-tree order anywhere.
Used to arbitrate between references; original code, derived from no package.

Source of the definitions: Neto, Sander, Campello and Nascimento, "Efficient
Computation of Multiple Density-Based Clustering Hierarchies"
(https://arxiv.org/pdf/1709.04545), section III.A: the hierarchy at each distance
threshold is the connected components of the mutual reachability graph with
heavier edges removed; and McInnes and Healy, "Accelerated Hierarchical Density
Clustering" (https://arxiv.org/pdf/1705.07321), section 2.2: a child below the
minimum cluster size falls out at that density level, two or more large children
are a split, stability is the sum of per-point density ranges. Campello, Moulavi
and Sander (2013) and Campello et al. (2015) could not be retrieved.

At threshold w a cluster loses all edges of weight >= w at once. Pieces with at
least m_cl points are children; two or more is a split, one means the cluster
shrinks, none means it disappears; every other point leaves at density 1/w.
Selection is bottom-up with the root excluded. The parent wins an exact stability
tie, as in scikit-learn-contrib/hdbscan; that rule was not checked in a paper.
"""

import math

import numpy as np
from sklearn.metrics import pairwise_distances


def mutual_reachability(x, ms, metric):
    d = pairwise_distances(
        x, metric={"euclidean": "euclidean", "manhattan": "manhattan"}[metric]
    )
    core = np.sort(d, axis=1)[:, min(ms, len(x) - 1)]  # ms-th other point
    m = np.maximum(d, np.maximum(core[:, None], core[None, :]))
    return m, core


def components(members, m, w):
    left, out = set(members), []
    while left:
        start = left.pop()
        group, stack = [start], [start]
        while stack:
            i = stack.pop()
            near = [j for j in left if m[i, j] < w - 1e-12 * w]
            for j in near:
                left.remove(j)
            group += near
            stack += near
        out.append(group)
    return out


def hdbscan_star(x, ms, mcs, metric, method="eom", graph=None):
    m, core = graph if graph is not None else mutual_reachability(x, ms, metric)
    n = len(x)
    clusters = []  # dict(birth, points{index: leave density}, children)

    def grow(members, birth):
        node = dict(birth=birth, members=list(members), leave={}, children=[])
        clusters.append(node)
        current = list(members)
        while current:
            inside = [m[i, j] for k, i in enumerate(current) for j in current[k + 1 :]]
            # The largest level at which this set stops being one component.
            levels = sorted(set(inside) | {core[i] for i in current}, reverse=True)
            for w in levels:
                parts = list(components(current, m, w))
                parts = [
                    p
                    for p in parts
                    if not (len(p) == 1 and core[p[0]] >= w - 1e-12 * w)
                ]
                gone = set(current) - {i for p in parts for i in p}
                if len(parts) != 1 or gone:
                    break
            else:
                w = 0.0
                parts, gone = [], set(current)
            density = math.inf if w == 0 else 1.0 / w
            big = [p for p in parts if len(p) >= mcs]
            leaving = set(current) - {i for p in big for i in p}
            for i in leaving:
                node["leave"][i] = density
            if len(big) >= 2:
                for p in big:
                    for i in p:
                        node["leave"][i] = density
                    node["children"].append(grow(p, density))
                return node
            if not big:
                return node
            current = big[0]
        return node

    root = grow(range(n), 0.0)

    def stability(c):
        return sum(
            0.0 if v == c["birth"] else v - c["birth"] for v in c["leave"].values()
        )

    def select(c):
        own = stability(c)
        if not c["children"]:
            return own, [c]
        results = [select(k) for k in c["children"]]
        total = sum(r[0] for r in results)
        chosen = [s for r in results for s in r[1]]
        if c is not root and not total > own:
            return own, [c]
        return total, chosen

    if method == "eom":
        chosen = select(root)[1]
    else:

        def leaves(c):
            return (
                [c]
                if not c["children"]
                else [s for k in c["children"] for s in leaves(k)]
            )

        chosen = leaves(root)
    chosen = [c for c in chosen if c is not root]
    labels = np.full(n, -1)
    for k, c in enumerate(chosen):
        labels[c["members"]] = k
    return labels


def check_without_ties(x, runs):
    """With every edge weight made distinct, this must agree with hdbscan's own
    linkage, condensing and extraction. Returns the number of comparisons."""
    from hdbscan._hdbscan_linkage import label
    from hdbscan._hdbscan_tree import compute_stability, condense_tree, get_clusters
    from scipy.sparse.csgraph import minimum_spanning_tree

    compared = 0
    for run in runs:
        for seed in range(5):
            m, core = mutual_reachability(x, run["min_samples"], run["metric"])
            u = np.random.default_rng(seed).uniform(size=m.shape)
            u = (u + u.T) / 2
            # SciPy treats weights below 1e-8 as absent edges.
            jittered = m * (1 + 1e-7 * u) + 1e-6 * (1 + u)
            np.fill_diagonal(jittered, 0)
            ours = hdbscan_star(
                x,
                run["min_samples"],
                run["min_cluster_size"],
                run["metric"],
                run["method"],
                (jittered, core),
            )
            t = minimum_spanning_tree(np.triu(jittered, 1)).tocoo()
            edges = np.array(
                sorted(zip(t.row, t.col, t.data, strict=True), key=lambda e: e[2]),
                dtype=float,
            )
            tree = condense_tree(label(edges), run["min_cluster_size"])
            theirs = get_clusters(
                tree,
                compute_stability(tree),
                run["method"],
                False,
                False,
                0.0,
                0,
                float("inf"),
            )[0]
            assert partition(ours) == partition(theirs), (run, seed)
            compared += 1
    return compared


def partition(labels):
    labels = list(labels)
    clusters = frozenset(
        frozenset(i for i, v in enumerate(labels) if v == u)
        for u in set(labels)
        if u >= 0
    )
    return clusters, frozenset(i for i, v in enumerate(labels) if v < 0)
