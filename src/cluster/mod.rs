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
/// Invalid parameters or input, or a numerical failure, for k-means, DBSCAN,
/// agglomerative clustering and Gaussian mixtures.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum ClusterError {
    /// Input has an unusable shape, such as no rows or no columns; the message
    /// names the problem.
    #[error("invalid input: {0}")]
    InvalidInput(&'static str),
    /// Input contains NaN or infinite values.
    #[error("input contains non-finite values")]
    NonFiniteInput,
    /// A parameter is out of range or inconsistent with the input; the message
    /// names the parameter.
    #[error("invalid parameter: {0}")]
    InvalidParameter(&'static str),
    /// A method that needs a fitted model was called before a successful fit.
    #[error("estimator is not fitted")]
    NotFitted,
    /// Input has a different number of features from the fitted model.
    #[error("input has {got} features, expected {expected}")]
    FeatureMismatch {
        /// Number of features the model was fitted on.
        expected: usize,
        /// Number of features in the input.
        got: usize,
    },
    /// An intermediate or final result left the finite `f64` range.
    #[error("numerical result is outside the finite f64 range")]
    NumericalOverflow,
    /// The algorithm could not produce a valid result for numerical reasons;
    /// the message names the failure.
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
