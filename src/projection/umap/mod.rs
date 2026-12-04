/// Distance functions UMAP uses for neighbour search, spectral initialisation
/// and transform.
pub(crate) mod distance;
/// Errors returned by [`Umap`].
pub mod error;
/// The fuzzy simplicial set built from the nearest-neighbour graph.
pub(crate) mod graph;
mod init;
/// Stochastic gradient descent layout of the embedding.
mod layout;
/// Exact nearest-neighbour search.
pub(crate) mod nn;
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
