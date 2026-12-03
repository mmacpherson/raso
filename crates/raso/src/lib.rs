//! Pure-Rust manifold projection and clustering.
//!
//! `raso` re-exports the workspace algorithm crates behind feature flags
//! (`umap`, `hdbscan`, `tsne`, `pca`, `mds`, `svd`, `kernel-pca`,
//! `spectral`, `isomap`, `pacmap`, and `cluster`, all enabled alongside `parallel`). Disable default features (or omit `parallel`) for
//! single-threaded or `wasm32-unknown-unknown` builds.

#[cfg(feature = "umap")]
pub use raso_umap as umap;

#[cfg(feature = "hdbscan")]
pub use raso_hdbscan as hdbscan;

#[cfg(feature = "tsne")]
pub use raso_tsne as tsne;

#[cfg(feature = "pca")]
pub use raso_pca as pca;

#[cfg(feature = "mds")]
pub use raso_mds as mds;

/// Uncentered truncated singular value decomposition.
#[cfg(feature = "svd")]
pub mod svd {
    pub use raso_pca::{SvdError, TruncatedSvd};
}
/// Nonlinear kernel principal component analysis.
#[cfg(feature = "kernel-pca")]
pub mod kernel_pca {
    pub use raso_pca::{Kernel, KernelPca, KernelPcaError};
}
#[cfg(any(feature = "spectral", feature = "isomap"))]
pub use raso_manifold as manifold;
#[cfg(feature = "spectral")]
pub mod spectral {
    pub use raso_manifold::{KnnGraph, ManifoldError, SpectralEmbedding};
}
#[cfg(feature = "isomap")]
pub mod isomap {
    pub use raso_manifold::{Isomap, ManifoldError};
}
#[cfg(feature = "pacmap")]
pub use raso_pacmap as pacmap;

#[cfg(feature = "cluster")]
pub use raso_cluster as cluster;
