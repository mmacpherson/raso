//! Dense, deterministic Laplacian Eigenmaps and Isomap in pure Rust.
//!
//! Exact nearest neighbors cost O(n² d); shortest paths and the bounded Jacobi
//! eigensolver cost O(n³), with O(n²) storage. These implementations target small
//! and medium datasets. No BLAS, native runtime or threads are required.
//! Disconnected neighborhood graphs are rejected, never silently repaired.

mod graph;
mod isomap;
mod spectral;

pub use graph::KnnGraph;
pub use isomap::{Isomap, IsomapModel};
pub use spectral::{SpectralEmbedding, SpectralEmbeddingModel};

use ndarray::ArrayView2;
use thiserror::Error;

/// Invalid parameters, invalid input or a numerical failure in spectral
/// embedding or Isomap.
#[derive(Debug, Clone, PartialEq, Error)]
#[non_exhaustive]
pub enum ManifoldError {
    /// The observer passed to a `fit_with` method asked to stop before the
    /// fit had a usable model.
    #[error("the fit was stopped before it had a usable model")]
    Interrupted,

    /// Input has fewer than two samples or zero features.
    #[error("input must have at least two samples and one feature")]
    InvalidShape,
    /// `n_neighbors` is zero or not less than the number of samples.
    #[error("n_neighbors must be in 1..n_samples")]
    InvalidNeighbors,
    /// `n_components` is zero or too large: at least `n_samples` for
    /// `SpectralEmbedding`, more than `n_samples` for `Isomap`.
    #[error("invalid output dimensionality for this sample count, got {0}")]
    InvalidComponents(usize),
    /// Input contains NaN or infinite values.
    #[error("input contains non-finite values")]
    NonFiniteInput,
    /// The affinity matrix has fewer than two rows, is not square, has a
    /// negative or nonzero-diagonal entry, or is asymmetric beyond rounding.
    #[error("affinity must be square, symmetric, nonnegative and zero-diagonal")]
    InvalidAffinity,
    /// The neighbourhood or affinity graph has more than one connected component.
    #[error("neighborhood graph is disconnected; increase n_neighbors")]
    DisconnectedGraph,
    /// A distance, degree, geodesic or output value is not finite in `f64`.
    #[error("numerical result is outside the finite f64 range")]
    NumericalOverflow,
    /// The symmetric eigensolver did not converge.
    #[error("symmetric eigensolver did not converge")]
    NoConvergence,
    #[error("input has {got} features, expected {expected}")]
    /// Input to `IsomapModel::transform` has a different feature count from the
    /// training data.
    FeatureMismatch {
        /// Feature count of the training data.
        expected: usize,
        /// Feature count of the input.
        got: usize,
    },
    /// The classical MDS step of [`Isomap`] failed.
    #[error("classical MDS failed: {0}")]
    Mds(#[from] crate::projection::mds::MdsError),
}

fn validate_data(data: ArrayView2<'_, f64>) -> Result<(), ManifoldError> {
    if data.nrows() < 2 || data.ncols() == 0 {
        return Err(ManifoldError::InvalidShape);
    }
    if data.iter().any(|v| !v.is_finite()) {
        return Err(ManifoldError::NonFiniteInput);
    }
    Ok(())
}

impl crate::progress::Interruptible for ManifoldError {
    fn interrupted() -> Self {
        Self::Interrupted
    }
}
