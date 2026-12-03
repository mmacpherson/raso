"""What umap-learn 0.6.0 starts from on two highly symmetric inputs, where an
iterative eigensolver can miss part of the spectrum. Only summary fractions are
stored; the inputs are rebuilt in Rust from their definitions.

    uv run --no-project --python 3.12 --with scikit-learn==1.9.1 \
        --with scipy==1.18.1 --with numpy==2.5.5 --with numba==0.68.1 \
        --with umap-learn==0.6.0 python tests/fixtures/generate/umap_symmetry.py

- circle: points evenly on the unit circle; raso's n_neighbors = 2 excludes the
  point itself, so umap-learn gets 3. Both starts should lie in the first
  sine/cosine frequency.
- chains: two mirrored irregular chains on a line, `gap` apart; raso 3,
  umap-learn 4. The first column should be the mode that separates the chains,
  which is antisymmetric under the mirror.

umap-learn's start is `spectral_layout` on its pruned fuzzy graph (`UMAP` itself
prunes away every edge when `n_epochs=0`). umap-learn 0.6.0 itself misses the
wanted modes on most of these (ARPACK starts from the all-ones vector, which is
orthogonal to them), so its fractions are a record, not the expected answer. For
each, the same fraction is also computed from a dense NumPy eigendecomposition of
umap-learn's own fuzzy graph.
"""

import warnings
from importlib.metadata import version

import numpy as np
from umap.spectral import spectral_layout
from umap.umap_ import fuzzy_simplicial_set

from _common import write

warnings.filterwarnings("ignore")
GAP = 2.5


def circle(n):
    t = 2 * np.pi * np.arange(n) / n
    return np.column_stack([np.cos(t), np.sin(t)])


def chains(half):
    steps = 1 + ((17 * np.arange(half)) % 31) / 31
    positions = GAP / 2 + np.concatenate([[0], np.cumsum(steps)[:-1]])
    return np.concatenate([-positions, positions])[:, None]


def first_frequency(column):
    n, c = len(column), column - column.mean()
    t = 2 * np.pi * np.arange(n) / n
    return round(
        float(((c @ np.cos(t)) ** 2 + (c @ np.sin(t)) ** 2) * 2 / n / (c @ c)), 6
    )


def antisymmetric(column):
    c = column - column.mean()
    odd = (c - np.roll(c, len(c) // 2)) / 2
    return round(float(odd @ odd / (c @ c)), 6)


def fuzzy_graph(x, neighbours):
    return fuzzy_simplicial_set(x, neighbours, np.random.RandomState(0), "euclidean")[
        0
    ].tocoo()


def start(x, neighbours):
    """umap-learn's spectral layout of the graph as its legacy pipeline prunes it
    for 500 epochs (umap_.py:1853-1858 at release-0.6.0)."""
    graph = fuzzy_graph(x, neighbours)
    graph.sum_duplicates()
    graph.data[graph.data < graph.data.max() / 500.0] = 0.0
    graph.eliminate_zeros()
    return np.asarray(
        spectral_layout(x, graph, 2, np.random.RandomState(0)), dtype=float
    )


def dense(x, neighbours):
    graph = fuzzy_graph(x, neighbours).toarray()
    scale = 1 / np.sqrt(graph.sum(0))
    values, vectors = np.linalg.eigh(
        np.eye(len(x)) - scale[:, None] * graph * scale[None, :]
    )
    return values[1:3], vectors[:, 1:3]


runs = {"circle": [], "chains": []}
for n in [60, 100, 101, 102, 128, 200, 400, 1000]:
    x = circle(n)
    runs["circle"].append(
        {
            "n": n,
            "umap_learn": [first_frequency(c) for c in start(x, 3).T],
            "dense": [first_frequency(c) for c in dense(x, 3)[1].T],
        }
    )
for n in [80, 100, 120, 160, 200]:
    x = chains(n // 2)
    values, vectors = dense(x, 4)
    runs["chains"].append(
        {
            "n": n,
            "umap_learn": [antisymmetric(c) for c in start(x, 4).T],
            "dense": [antisymmetric(c) for c in vectors.T],
            "dense_eigenvalues": [float(f"{v:.6g}") for v in values],
        }
    )
write(
    "umap/symmetric_starts.json",
    "umap_symmetry.py",
    {
        name: version(name)
        for name in ["umap-learn", "numba", "numpy", "scipy", "scikit-learn"]
    },
    {"gap": GAP, **runs},
)
