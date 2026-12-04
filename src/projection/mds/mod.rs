//! Classical multidimensional scaling with a pure-Rust symmetric eigensolver.
//!
//! Classical MDS diagonalizes the double-centered squared-distance matrix. It
//! preserves Euclidean distances when enough positive eigenmodes are retained;
//! unlike iterative metric/nonmetric MDS, it does not optimize raw stress.
//! The dense algorithm uses O(n²) memory and O(n³) work per Jacobi sweep (bounded
//! to 100 sweeps). It is intended for small and medium collections of points.

use crate::linalg::symmetric_eigen_descending;
use ndarray::{Array1, Array2, ArrayView2};
use thiserror::Error;

/// Invalid input or a numerical failure while fitting classical MDS.
#[derive(Debug, Clone, PartialEq, Error)]
#[non_exhaustive]
pub enum MdsError {
    /// Input has zero samples.
    #[error("input has zero samples")]
    EmptyInput,
    /// Feature input has zero columns.
    #[error("input has zero features")]
    ZeroFeatures,
    /// `n_components` is zero or exceeds the number of samples.
    #[error("n_components must be in 1..={n_samples}, got {n_components}")]
    InvalidComponents {
        /// Requested number of output dimensions.
        n_components: usize,
        /// Number of samples in the input.
        n_samples: usize,
    },
    /// The distance matrix is not square.
    #[error("distance matrix must be square")]
    NonSquareDistances,
    /// Input contains NaN or infinite values.
    #[error("input contains a non-finite value")]
    NonFiniteInput,
    /// Distances are negative, asymmetric or have a nonzero diagonal beyond
    /// the roundoff tolerance of [`Mds::fit_distances`].
    #[error("distances must be nonnegative, symmetric and zero-diagonal")]
    InvalidDistances,
    /// A distance, its square or the embedding is not representable in `f64`.
    #[error("numerical result is outside the finite f64 range")]
    NumericalOverflow,
    /// The symmetric eigendecomposition did not converge.
    #[error("symmetric eigendecomposition did not converge")]
    NoConvergence,
}

/// Classical MDS configuration.
///
/// Only positive eigenmodes larger than floating-point roundoff contribute to
/// the embedding. Extra requested dimensions are zero-filled; all eigenvalues,
/// including negative values for non-Euclidean distances, remain available via
/// [`MdsModel::eigenvalues`]. No additive correction to non-Euclidean distances
/// is applied. Eigenvector signs and bases of repeated eigenspaces are
/// arbitrary.
#[derive(Debug, Clone)]
pub struct Mds {
    n_components: usize,
}

/// A fitted classical MDS, returned by [`Mds::fit`] and [`Mds::fit_distances`]:
/// the embedding and the full spectrum. MDS defines no out-of-sample
/// transform.
#[derive(Debug, Clone)]
pub struct MdsModel {
    embedding: Array2<f64>,
    eigenvalues: Array1<f64>,
}

impl MdsModel {
    /// The embedding, shape `(n_samples, n_components)`.
    pub fn embedding(&self) -> &Array2<f64> {
        &self.embedding
    }

    /// All centered-Gram eigenvalues in descending order.
    pub fn eigenvalues(&self) -> &Array1<f64> {
        &self.eigenvalues
    }

    /// The embedding, consuming the model.
    pub fn into_embedding(self) -> Array2<f64> {
        self.embedding
    }
}

impl Default for Mds {
    fn default() -> Self {
        Self::new()
    }
}

impl Mds {
    /// Create a classical MDS with two output dimensions.
    pub fn new() -> Self {
        Self { n_components: 2 }
    }

    /// Set the number of output dimensions, in `1..=n_samples`.
    #[must_use]
    pub fn n_components(mut self, n: usize) -> Self {
        self.n_components = n;
        self
    }

    fn validate_size(&self, n: usize) -> Result<(), MdsError> {
        if n == 0 {
            return Err(MdsError::EmptyInput);
        }
        if self.n_components == 0 || self.n_components > n {
            return Err(MdsError::InvalidComponents {
                n_components: self.n_components,
                n_samples: n,
            });
        }
        Ok(())
    }

    /// Embed finite feature rows using their Euclidean distances.
    ///
    /// Computing distances adds O(n² d) work. Noncontiguous ndarray views are
    /// accepted.
    pub fn fit(&self, data: ArrayView2<'_, f64>) -> Result<MdsModel, MdsError> {
        let (n, d) = data.dim();
        self.validate_size(n)?;
        if d == 0 {
            return Err(MdsError::ZeroFeatures);
        }
        if data.iter().any(|v| !v.is_finite()) {
            return Err(MdsError::NonFiniteInput);
        }
        let mut distances = Array2::zeros((n, n));
        for i in 0..n {
            for j in 0..i {
                // hypot avoids squaring overflow when the distance itself is representable.
                let mut distance = 0.0_f64;
                for feature in 0..d {
                    distance = distance.hypot(data[[i, feature]] - data[[j, feature]]);
                }
                if !distance.is_finite() {
                    return Err(MdsError::NumericalOverflow);
                }
                distances[[i, j]] = distance;
                distances[[j, i]] = distance;
            }
        }
        self.fit_distances(distances.view())
    }

    /// Fit and return the embedding: [`fit`](Self::fit) followed by
    /// [`MdsModel::into_embedding`].
    pub fn fit_transform(&self, data: ArrayView2<'_, f64>) -> Result<Array2<f64>, MdsError> {
        Ok(self.fit(data)?.into_embedding())
    }

    /// Fit precomputed distances and return the embedding:
    /// [`fit_distances`](Self::fit_distances) followed by
    /// [`MdsModel::into_embedding`].
    pub fn fit_transform_distances(
        &self,
        distances: ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, MdsError> {
        Ok(self.fit_distances(distances)?.into_embedding())
    }

    /// Embed a square, symmetric, nonnegative matrix of pairwise distances.
    ///
    /// Symmetry, nonnegativity and zero-diagonal checks allow absolute roundoff
    /// `1e-12 * max(1, largest distance)`. Accepted pairs are averaged, tiny
    /// negative entries clamped to zero, and the diagonal cleared. Distances
    /// whose squares overflow or underflow are rejected. Coordinate truncation
    /// uses a scale-relative threshold, not an absolute distance cutoff.
    pub fn fit_distances(&self, distances: ArrayView2<'_, f64>) -> Result<MdsModel, MdsError> {
        let (n, columns) = distances.dim();
        self.validate_size(n)?;
        if columns != n {
            return Err(MdsError::NonSquareDistances);
        }
        if distances.iter().any(|v| !v.is_finite()) {
            return Err(MdsError::NonFiniteInput);
        }
        let largest = distances.iter().copied().fold(0.0_f64, f64::max);
        let tolerance = 1e-12 * largest.max(1.0);
        let mut squared = Array2::zeros((n, n));
        let mut scale = 0.0_f64;
        for i in 0..n {
            if distances[[i, i]].abs() > tolerance {
                return Err(MdsError::InvalidDistances);
            }
            for j in 0..i {
                let a = distances[[i, j]];
                let b = distances[[j, i]];
                if a < -tolerance || b < -tolerance || (a - b).abs() > tolerance {
                    return Err(MdsError::InvalidDistances);
                }
                let value = (0.5 * a + 0.5 * b).max(0.0);
                scale = scale.max(value);
                squared[[i, j]] = value;
                squared[[j, i]] = value;
            }
        }
        if scale == 0.0 {
            return Ok(MdsModel {
                embedding: Array2::zeros((n, self.n_components)),
                eigenvalues: Array1::zeros(n),
            });
        }
        let square_scale = scale * scale;
        if !square_scale.is_finite() || square_scale == 0.0 {
            return Err(MdsError::NumericalOverflow);
        }
        squared.mapv_inplace(|value| (value / scale).powi(2));
        let means = Array1::from_iter(squared.rows().into_iter().map(|row| row.sum() / n as f64));
        let grand_mean = means.sum() / n as f64;
        for i in 0..n {
            for j in 0..n {
                squared[[i, j]] = -0.5 * (squared[[i, j]] - means[i] - means[j] + grand_mean);
            }
        }
        let (normalized_values, vectors) =
            symmetric_eigen_descending(squared).map_err(|_| MdsError::NoConvergence)?;
        let largest_eigenvalue = normalized_values.iter().copied().fold(0.0_f64, f64::max);
        let cutoff = 64.0 * f64::EPSILON * n as f64 * largest_eigenvalue;
        let mut embedding = Array2::zeros((n, self.n_components));
        for component in 0..self.n_components {
            let value = normalized_values[component];
            if value > cutoff {
                let length = value.sqrt() * scale;
                for row in 0..n {
                    embedding[[row, component]] = vectors[[row, component]] * length;
                }
            }
        }
        let values = normalized_values.mapv(|value| value * square_scale);
        if values
            .iter()
            .chain(embedding.iter())
            .any(|v| !v.is_finite())
        {
            return Err(MdsError::NumericalOverflow);
        }
        Ok(MdsModel {
            embedding,
            eigenvalues: values,
        })
    }
}
