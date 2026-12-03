"""umap-learn 0.6.0 legacy spectral-layout fixtures for src/projection/umap/spectral.rs.

    uv run --no-project --python 3.12 --with scikit-learn==1.9.1 \
        --with scipy==1.18.1 --with numpy==2.5.5 --with numba==0.68.1 \
        --with umap-learn==0.6.0 \
        python -I tests/umap_helpers/generate_spectral_fixture.py

`make fixtures` runs this with the other generators and `make fixtures-check`
verifies the result. The file lives beside this script because the crate's unit
tests in src/projection/umap/spectral.rs include it by that path.

For each case: the input X, umap-learn's fuzzy graph pruned as
simplicial_set_embedding does for the legacy pipeline with 500 epochs
(umap_.py:1853-1858), and spectral.spectral_layout on that graph
(compatibility_layout=True). Signs/rotations of eigenvectors are arbitrary, so
the Rust tests compare up to those. Connected cases also store the smallest
Laplacian eigenvalues and the initial embedding after legacy noise and [0, 10]
min-max rescaling. For the disconnected case the per-component
meta layout (component_layout / the +-unit vectors) is also stored.
"""

import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import scipy.sparse.csgraph
from umap.spectral import component_layout, spectral_layout
from umap.umap_ import fuzzy_simplicial_set, noisy_scale_coords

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
    if n_comp == 1:
        # Smallest eigenvalues of the normalized Laplacian (spectral.py:634-640),
        # so tests can check the retained eigenvectors are not in a repeated
        # eigenspace (where sign-only comparison would be meaningless).
        a = graph.toarray()
        d = 1.0 / np.sqrt(a.sum(axis=0))
        lap = np.eye(a.shape[0]) - d[:, None] * a * d[None, :]
        out["eigenvalues"] = np.linalg.eigvalsh(lap)[: dim + 2].tolist()
        # Legacy init after noise and the final min-max (umap_.py:1890-1893,
        # 1994-1999), with RandomState(42) for the noise.
        noisy = noisy_scale_coords(
            layout, np.random.RandomState(42), max_coord=10, noise=0.0001
        )
        rescaled = 10.0 * (noisy - noisy.min(0)) / (noisy.max(0) - noisy.min(0))
        out["init_rescaled"] = np.asarray(rescaled, dtype=float).tolist()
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
        "packages": {
            name: version(name)
            for name in ["umap-learn", "numba", "numpy", "scipy", "scikit-learn"]
        },
        "python": sys.version.split()[0],
        "cases": cases,
    }
    OUT.write_text(json.dumps(payload))


if __name__ == "__main__":
    main()
