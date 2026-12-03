//! Pure-Rust dimensionality reduction and clustering.
//!
//! `raso` organizes its algorithms into two uniform namespaces behind additive
//! Cargo feature flags:
//!
//! - [`projection`] — `pca`, `svd`, `kernel-pca`, `mds`, `spectral`, `isomap`,
//!   `pacmap`, `tsne`, and `umap`
//! - [`cluster`] — `hdbscan`, `kmeans`, `dbscan`, `agglomerative`, and `gmm`
//!
//! All features plus `parallel` (Rayon) are enabled by default. Disable default
//! features (or omit `parallel`) for single-threaded or `wasm32-unknown-unknown`
//! builds.

#[cfg(any(
    feature = "pca",
    feature = "mds",
    feature = "spectral",
    feature = "umap"
))]
mod linalg;

#[cfg(any(
    feature = "umap",
    feature = "tsne",
    feature = "hdbscan",
    feature = "dbscan",
    feature = "agglomerative"
))]
mod metric;
#[cfg(any(
    feature = "umap",
    feature = "tsne",
    feature = "hdbscan",
    feature = "dbscan",
    feature = "agglomerative"
))]
pub use metric::{DistanceError, DistanceMetric};

#[cfg(any(
    feature = "spectral",
    feature = "isomap",
    feature = "pacmap",
    feature = "tsne",
    feature = "hdbscan",
    feature = "kmeans",
    feature = "dbscan",
    feature = "agglomerative",
    feature = "umap"
))]
mod pairwise;

#[cfg(any(
    feature = "pca",
    feature = "svd",
    feature = "kernel-pca",
    feature = "mds",
    feature = "spectral",
    feature = "isomap",
    feature = "pacmap",
    feature = "tsne",
    feature = "umap"
))]
pub mod projection;

#[cfg(any(
    feature = "hdbscan",
    feature = "kmeans",
    feature = "dbscan",
    feature = "agglomerative",
    feature = "gmm"
))]
pub mod cluster;
