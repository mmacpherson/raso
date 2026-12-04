//! Dimensionality reduction and manifold projection algorithms.

pub mod manifold;
pub mod mds;
pub mod pacmap;
pub mod pca;

/// t-distributed stochastic neighbor embedding (t-SNE).
pub mod tsne;

/// Uniform Manifold Approximation and Projection (UMAP).
pub mod umap;

pub use manifold::{Isomap, IsomapModel};
pub use manifold::{KnnGraph, SpectralEmbedding, SpectralEmbeddingModel};
pub use mds::{Mds, MdsModel};
pub use pacmap::{Pacmap, PacmapInit, PacmapModel};
pub use pca::{Kernel, KernelPca, KernelPcaModel};
pub use pca::{Pca, PcaModel, Ppca, PpcaModel, PpcaSolver, PpcaStop};
pub use pca::{TruncatedSvd, TruncatedSvdModel};
pub use tsne::{Tsne, TsneModel};
pub use umap::{Umap, UmapInit, UmapModel};
