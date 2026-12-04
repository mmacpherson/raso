//! Dimensionality reduction and manifold projection algorithms.

pub mod pca;

pub mod mds;

pub mod manifold;

pub mod pacmap;

/// t-distributed stochastic neighbor embedding (t-SNE).
pub mod tsne;

/// Uniform Manifold Approximation and Projection (UMAP).
pub mod umap;

pub use pca::{Pca, Ppca, PpcaSolver, PpcaStop};

pub use pca::TruncatedSvd;

pub use pca::{Kernel, KernelPca};

pub use mds::Mds;

pub use manifold::{KnnGraph, SpectralEmbedding};

pub use manifold::Isomap;

pub use pacmap::{Pacmap, PacmapInit};

pub use tsne::Tsne;

pub use umap::{Umap, UmapInit};
