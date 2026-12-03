"""umap-learn 0.6.0 legacy spectral-layout fixtures for src/projection/umap/spectral.rs.

    uv run --no-project --python 3.12 --with umap-learn==0.6.0 \
        python -I tests/umap_helpers/generate_spectral_fixture.py

For each case: the input X, umap-learn's fuzzy graph pruned as
simplicial_set_embedding does for the legacy pipeline with 500 epochs
(umap_.py:1853-1858), and spectral.spectral_layout on that graph
(compatibility_layout=True). Signs/rotations of eigenvectors are arbitrary, so
the Rust tests compare up to those. For the disconnected case the per-component
meta layout (component_layout / the +-unit vectors) is also stored.
"""

import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse.csgraph
import umap
from umap.spectral import component_layout, spectral_layout
from umap.umap_ import fuzzy_simplicial_set

OUT = Path(__file__).resolve().parent / "spectral_layout.json"


def pruned_graph(x, n_neighbors):
    graph, _, _ = fuzzy_simplicial_set(
        x, n_neighbors, np.random.RandomState(0), "euclidean"
    )
    graph = graph.tocoo()
    graph.sum_duplicates()
    graph.data[graph.data < graph.data.max() / 500.0] = 0.0
    graph.eliminate_zeros()
    return graph


def blobs(rng, centers, n_per, scale):
    return np.vstack([rng.normal(c, scale, size=(n_per, len(c))) for c in centers])


def case(name, x, n_neighbors, dim=2):
    graph = pruned_graph(x, n_neighbors)
    n_comp, labels = scipy.sparse.csgraph.connected_components(graph)
    layout = spectral_layout(x, graph, dim, np.random.RandomState(0))
    out = {
        "name": name,
        "x": np.round(x, 12).tolist(),
        "dim": dim,
        "rows": graph.row.tolist(),
        "cols": graph.col.tolist(),
        "weights": graph.data.astype(float).tolist(),
        "n_components": int(n_comp),
        "labels": labels.tolist(),
        "layout": np.asarray(layout, dtype=float).tolist(),
    }
    if n_comp > 2 * dim:
        out["meta"] = component_layout(
            x, n_comp, labels, dim, np.random.RandomState(0)
        ).tolist()
    return out


def main():
    rng = np.random.default_rng(20260)
    connected_small = blobs(rng, [[0, 0, 0], [2.5, 0, 0], [0, 2.5, 1]], 30, 0.8)
    connected_large = blobs(
        rng, [[0, 0, 0, 0], [3, 0, 0, 0], [0, 3, 0, 1], [3, 3, 1, 0]], 90, 0.9
    )
    # Six tight blobs: six graph components > 2 * dim, so component_layout runs.
    # Centres are close enough that exp(-d^2) between centroids stays positive
    # and the centroid affinity graph is connected.
    centres = [[1.2 * i, 0.9 * (i % 2), 0.3 * i] for i in range(6)]
    disconnected = blobs(rng, centres, 25, 0.04)
    cases = [
        case("connected_dense_path", connected_small, 10),
        case("connected_lanczos_path", connected_large, 15),
        case("disconnected_six", disconnected, 10),
    ]
    payload = {
        "generator": "tests/umap_helpers/generate_spectral_fixture.py",
        "umap_learn": umap.__version__,
        "numpy": np.__version__,
        "python": sys.version.split()[0],
        "cases": cases,
    }
    OUT.write_text(json.dumps(payload))


if __name__ == "__main__":
    main()
