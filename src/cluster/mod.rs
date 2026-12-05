//! Unsupervised clustering algorithms.

pub mod agglomerative;
mod common;
pub mod dbscan;
pub mod gmm;
pub mod hdbscan;
pub mod kmeans;

pub use crate::metric::DistanceMetric;
pub use agglomerative::{Agglomerative, AgglomerativeModel, Linkage};
pub use dbscan::{Dbscan, DbscanModel};
pub use gmm::{CovarianceType, Covariances, GaussianMixture, GaussianMixtureModel, Precisions};
pub use hdbscan::{Hdbscan, HdbscanModel};
pub use kmeans::{KMeans, KMeansModel};

/// Invalid parameters or input, or a numerical failure, for k-means, DBSCAN,
/// agglomerative clustering and Gaussian mixtures.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum ClusterError {
    /// The observer passed to a `fit_with` method asked to stop before the
    /// fit had a usable model.
    #[error("the fit was stopped before it had a usable model")]
    Interrupted,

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

impl crate::progress::Interruptible for ClusterError {
    fn interrupted() -> Self {
        Self::Interrupted
    }
}
