//! Exact, pure-Rust clustering with deterministic seeded initialization.
mod agglomerative;
mod common;
mod dbscan;
mod gmm;
mod kmeans;
pub use agglomerative::{Agglomerative, Linkage};
pub use common::DistanceMetric;
pub use dbscan::Dbscan;
pub use gmm::{CovarianceType, Covariances, GaussianMixture};
pub use kmeans::KMeans;

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ClusterError {
    #[error("invalid input: {0}")]
    InvalidInput(&'static str),
    #[error("input contains non-finite values")]
    NonFiniteInput,
    #[error("invalid parameter: {0}")]
    InvalidParameter(&'static str),
    #[error("estimator is not fitted")]
    NotFitted,
    #[error("feature count does not match")]
    FeatureMismatch,
    #[error("numerical failure: {0}")]
    NumericalError(&'static str),
}
