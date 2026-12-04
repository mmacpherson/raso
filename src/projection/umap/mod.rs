/// Distance functions UMAP uses for neighbour search, spectral initialisation
/// and transform.
pub mod distance;
/// Errors returned by [`Umap`].
pub mod error;
/// The fuzzy simplicial set built from the nearest-neighbour graph.
pub mod graph;
mod init;
/// Stochastic gradient descent layout of the embedding.
pub mod layout;
/// Exact nearest-neighbour search.
pub mod nn;
mod spectral;
/// The [`Umap`] estimator.
#[allow(
    clippy::module_inception,
    reason = "the module is named after its estimator"
)]
pub mod umap;

pub use distance::DistanceMetric;
pub use error::UmapError;
pub use init::UmapInit;
pub use umap::{Umap, UmapModel};
