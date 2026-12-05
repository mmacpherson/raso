"""Pure-Rust dimensionality reduction and clustering for Python (abi3 wheels).

Every ``fit``, ``fit_transform`` and ``fit_predict`` takes ``callback=``: see
:class:`Progress` and :data:`ProgressCallback` for the contract.
"""

from __future__ import annotations

from ._cluster import (
    DBSCAN,
    HDBSCAN,
    AgglomerativeClustering,
    GaussianMixture,
    KMeans,
)
from ._cluster import _SelectionMethod as SelectionMethod
from ._dr import (
    MDS,
    PCA,
    PPCA,
    TSNE,
    UMAP,
    Isomap,
    KernelPCA,
    Metric,
    PaCMAP,
    SpectralEmbedding,
    TruncatedSVD,
)
from ._progress import Interrupted, PhaseName, Progress, ProgressCallback

__all__ = [
    "DBSCAN",
    "HDBSCAN",
    "MDS",
    "PCA",
    "PPCA",
    "TSNE",
    "UMAP",
    "AgglomerativeClustering",
    "GaussianMixture",
    "Interrupted",
    "Isomap",
    "KMeans",
    "KernelPCA",
    "PaCMAP",
    "PhaseName",
    "Progress",
    "ProgressCallback",
    "SpectralEmbedding",
    "TruncatedSVD",
]
