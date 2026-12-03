//! Dense, deterministic Laplacian Eigenmaps and Isomap in pure Rust.
//!
//! Exact nearest neighbors cost O(n² d); shortest paths and the bounded Jacobi
//! eigensolver cost O(n³), with O(n²) storage. These implementations target small
//! and medium datasets. No BLAS, native runtime or threads are required.
//! Disconnected neighborhood graphs are rejected, never silently repaired.

mod graph;
#[cfg(feature = "isomap")]
mod isomap;
#[cfg(feature = "spectral")]
mod spectral;

pub use graph::KnnGraph;
#[cfg(feature = "isomap")]
pub use isomap::Isomap;
#[cfg(feature = "spectral")]
pub use spectral::SpectralEmbedding;

use ndarray::ArrayView2;
use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Error)]
#[non_exhaustive]
pub enum ManifoldError {
    #[error("input must have at least two samples and one feature")]
    InvalidShape,
    #[error("n_neighbors must be in 1..n_samples")]
    InvalidNeighbors,
    #[error("invalid output dimensionality for this sample count, got {0}")]
    InvalidComponents(usize),
    #[error("input contains non-finite values")]
    NonFiniteInput,
    #[error("affinity must be square, symmetric, nonnegative and zero-diagonal")]
    InvalidAffinity,
    #[error("neighborhood graph is disconnected; increase n_neighbors")]
    DisconnectedGraph,
    #[error("numerical result is outside the finite f64 range")]
    NumericalOverflow,
    #[error("symmetric eigensolver did not converge")]
    NoConvergence,
    #[error("model has not been fitted")]
    NotFitted,
    #[error("input has {got} features, expected {expected}")]
    FeatureMismatch { expected: usize, got: usize },
    #[cfg(feature = "isomap")]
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
