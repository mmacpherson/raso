"""Pure-Rust dimensionality reduction and clustering for Python (abi3 wheels)."""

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
    "Isomap",
    "KMeans",
    "KernelPCA",
    "PaCMAP",
    "SpectralEmbedding",
    "TruncatedSVD",
]
