/// Perplexity-matched joint probabilities of the input data.
pub mod affinity;
/// Distance functions used to compute t-SNE affinities.
pub mod distance;
/// Errors returned by [`Tsne`].
pub mod error;
/// The [`Tsne`] estimator.
#[allow(
    clippy::module_inception,
    reason = "the module is named after its estimator"
)]
pub mod tsne;

pub use affinity::joint_probabilities;
pub use distance::DistanceMetric;
pub use error::TsneError;
pub use tsne::{Tsne, TsneModel};
