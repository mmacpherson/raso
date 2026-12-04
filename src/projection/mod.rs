//! Dimensionality reduction and manifold projection algorithms.

#[cfg(any(feature = "pca", feature = "svd", feature = "kernel-pca"))]
pub mod pca;

#[cfg(feature = "mds")]
pub mod mds;

#[cfg(any(feature = "spectral", feature = "isomap"))]
pub mod manifold;

#[cfg(feature = "pacmap")]
pub mod pacmap;

/// t-distributed stochastic neighbor embedding (t-SNE).
#[cfg(feature = "tsne")]
pub mod tsne;

/// Uniform Manifold Approximation and Projection (UMAP).
#[cfg(feature = "umap")]
pub mod umap;

#[cfg(feature = "pca")]
pub use pca::{Pca, Ppca, PpcaSolver, PpcaStop};

#[cfg(feature = "svd")]
pub use pca::TruncatedSvd;

#[cfg(feature = "kernel-pca")]
pub use pca::{Kernel, KernelPca};

#[cfg(feature = "mds")]
pub use mds::Mds;

#[cfg(feature = "spectral")]
pub use manifold::{KnnGraph, SpectralEmbedding};

#[cfg(feature = "isomap")]
pub use manifold::Isomap;

#[cfg(feature = "pacmap")]
pub use pacmap::{Pacmap, PacmapInit};

#[cfg(feature = "tsne")]
pub use tsne::Tsne;

#[cfg(feature = "umap")]
pub use umap::{Umap, UmapInit};
