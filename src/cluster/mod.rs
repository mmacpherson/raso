//! Unsupervised clustering algorithms.

#[cfg(any(
    feature = "kmeans",
    feature = "dbscan",
    feature = "agglomerative",
    feature = "gmm"
))]
mod common;

#[cfg(feature = "hdbscan")]
pub mod hdbscan;

#[cfg(feature = "kmeans")]
pub mod kmeans;

#[cfg(feature = "dbscan")]
pub mod dbscan;

#[cfg(feature = "agglomerative")]
pub mod agglomerative;

#[cfg(feature = "gmm")]
pub mod gmm;

#[cfg(any(feature = "dbscan", feature = "agglomerative"))]
pub use crate::metric::DistanceMetric;

#[cfg(feature = "hdbscan")]
pub use hdbscan::Hdbscan;

#[cfg(feature = "kmeans")]
pub use kmeans::KMeans;

#[cfg(feature = "dbscan")]
pub use dbscan::Dbscan;

#[cfg(feature = "agglomerative")]
pub use agglomerative::{Agglomerative, Linkage};

#[cfg(feature = "gmm")]
pub use gmm::{CovarianceType, Covariances, GaussianMixture, Precisions};

#[cfg(any(
    feature = "kmeans",
    feature = "dbscan",
    feature = "agglomerative",
    feature = "gmm"
))]
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum ClusterError {
    #[error("invalid input: {0}")]
    InvalidInput(&'static str),
    #[error("input contains non-finite values")]
    NonFiniteInput,
    #[error("invalid parameter: {0}")]
    InvalidParameter(&'static str),
    #[error("estimator is not fitted")]
    NotFitted,
    #[error("input has {got} features, expected {expected}")]
    FeatureMismatch { expected: usize, got: usize },
    #[error("numerical result is outside the finite f64 range")]
    NumericalOverflow,
    #[error("numerical failure: {0}")]
    NumericalError(&'static str),
}

#[cfg(any(feature = "dbscan", feature = "agglomerative"))]
impl From<crate::metric::DistanceError> for ClusterError {
    fn from(error: crate::metric::DistanceError) -> Self {
        use crate::metric::DistanceError;
        match error {
            DistanceError::FeatureMismatch { expected, got } => {
                Self::FeatureMismatch { expected, got }
            }
            DistanceError::NonFiniteInput => Self::NonFiniteInput,
            DistanceError::Overflow => Self::NumericalOverflow,
        }
    }
}
