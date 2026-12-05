use super::{KnnGraph, ManifoldError, graph::connected};
use crate::Progress;
use crate::linalg::{solver_error, symmetric_eigen_descending_observed};
use crate::progress::{Checkpoints, Observe, Silent, Watch};
use ndarray::{Array1, Array2, ArrayView2};
use std::ops::ControlFlow;

/// Largest accepted asymmetry `|a[i][j] - a[j][i]|` in an affinity matrix,
/// relative to its largest entry. Matches scikit-learn's absolute `1e-10`
/// symmetry tolerance for affinities scaled to `[0, 1]`.
const SYMMETRY_TOLERANCE: f64 = 1e-10;

/// Normalized-Laplacian Eigenmaps with a deterministic dense eigensolver.
///
/// Returns `D^-1/2 u` for the smallest nontrivial eigenvectors of
/// `I-D^-1/2 W D^-1/2`. Columns are D-orthonormal, not Euclidean-normalized.
/// Self edges are excluded. The connected graph's trivial eigenvector is dropped.
/// Eigenvector signs and bases within repeated eigenspaces are arbitrary.
///
/// Results are reproducible for the same data, parameters, seed, platform and
/// build, but not guaranteed bit-identical across platforms (for example
/// native Linux and WebAssembly give visibly different layouts of equal
/// quality); see "Reproducibility" in the README.
#[derive(Debug, Clone)]
pub struct SpectralEmbedding {
    n_neighbors: usize,
    n_components: usize,
}

/// A fitted spectral embedding, returned by [`SpectralEmbedding::fit`] and
/// [`SpectralEmbedding::fit_affinity`]: the embedding, its eigenvalues, and
/// the affinity and Laplacian it came from. Spectral embedding defines no
/// out-of-sample transform.
#[derive(Debug, Clone)]
pub struct SpectralEmbeddingModel {
    embedding: Array2<f64>,
    eigenvalues: Array1<f64>,
    affinity: Array2<f64>,
    laplacian: Array2<f64>,
}

impl SpectralEmbeddingModel {
    /// The embedding, shape `(n_samples, n_components)`.
    pub fn embedding(&self) -> &Array2<f64> {
        &self.embedding
    }
    /// Selected nontrivial Laplacian eigenvalues in ascending order.
    pub fn eigenvalues(&self) -> &Array1<f64> {
        &self.eigenvalues
    }
    /// Symmetrised affinity matrix used by the fit.
    pub fn affinity(&self) -> &Array2<f64> {
        &self.affinity
    }
    /// Normalized Laplacian `I - D^-1/2 W D^-1/2` of the fit.
    pub fn normalized_laplacian(&self) -> &Array2<f64> {
        &self.laplacian
    }
    /// The embedding, consuming the model.
    pub fn into_embedding(self) -> Array2<f64> {
        self.embedding
    }
}

impl Default for SpectralEmbedding {
    fn default() -> Self {
        Self::new()
    }
}
impl SpectralEmbedding {
    /// Create a spectral embedding with 5 neighbours and 2 components.
    pub fn new() -> Self {
        Self {
            n_neighbors: 5,
            n_components: 2,
        }
    }
    /// Number of nearest neighbours of each point, **excluding the point
    /// itself** (default 5). scikit-learn's `SpectralEmbedding` counts the
    /// point as one of its `n_neighbors`, so its value equals raso's plus one.
    #[must_use]
    pub fn n_neighbors(mut self, k: usize) -> Self {
        self.n_neighbors = k;
        self
    }
    /// Set the number of output dimensions (default 2), in `1..n_samples`.
    #[must_use]
    pub fn n_components(mut self, k: usize) -> Self {
        self.n_components = k;
        self
    }
    /// Embed the k-nearest-neighbour affinity of the rows (see [`KnnGraph`]).
    pub fn fit(&self, data: ArrayView2<'_, f64>) -> Result<SpectralEmbeddingModel, ManifoldError> {
        self.fit_observed(data, &mut Checkpoints::new(Silent))
    }

    /// [`fit`](Self::fit), calling `observer` with [`Progress`] at
    /// each checkpoint: a `Neighbors` segment for the neighbour graph in blocks
    /// of rows, then one `Eigensolver` segment per Jacobi sweep, whose units are the sweep's pivot rows.
    ///
    /// If the observer returns `ControlFlow::Break(())`, the fit stops at that
    /// checkpoint and returns [`ManifoldError::Interrupted`]: this estimator has no
    /// usable partial result. With an observer that always continues, the
    /// result is bit-identical to `fit`.
    ///
    /// [`Progress`]: crate::Progress
    pub fn fit_with<F>(
        &self,
        data: ArrayView2<'_, f64>,
        observer: F,
    ) -> Result<SpectralEmbeddingModel, ManifoldError>
    where
        F: FnMut(&Progress) -> ControlFlow<()>,
    {
        self.fit_observed(data, &mut Checkpoints::new(Watch(observer)))
    }

    pub(crate) fn fit_observed<O: Observe>(
        &self,
        data: ArrayView2<'_, f64>,
        checkpoints: &mut Checkpoints<O>,
    ) -> Result<SpectralEmbeddingModel, ManifoldError> {
        let graph = KnnGraph::from_data_observed(data, self.n_neighbors, checkpoints)?;
        self.fit_affinity_observed(graph.affinity().view(), checkpoints)
    }
    /// Fit and return the embedding: [`fit`](Self::fit) followed by
    /// [`SpectralEmbeddingModel::into_embedding`].
    pub fn fit_transform(&self, data: ArrayView2<'_, f64>) -> Result<Array2<f64>, ManifoldError> {
        Ok(self.fit(data)?.into_embedding())
    }

    /// [`fit_transform`](Self::fit_transform) with an observer, as
    /// [`fit_with`](Self::fit_with).
    pub fn fit_transform_with<F>(
        &self,
        data: ArrayView2<'_, f64>,
        observer: F,
    ) -> Result<Array2<f64>, ManifoldError>
    where
        F: FnMut(&Progress) -> ControlFlow<()>,
    {
        Ok(self.fit_with(data, observer)?.into_embedding())
    }
    /// Fit an affinity matrix and return the embedding:
    /// [`fit_affinity`](Self::fit_affinity) followed by
    /// [`SpectralEmbeddingModel::into_embedding`].
    pub fn fit_transform_affinity(
        &self,
        a: ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, ManifoldError> {
        Ok(self.fit_affinity(a)?.into_embedding())
    }

    /// [`fit_transform_affinity`](Self::fit_transform_affinity) with an observer, as
    /// [`fit_affinity_with`](Self::fit_affinity_with).
    pub fn fit_transform_affinity_with<F>(
        &self,
        a: ArrayView2<'_, f64>,
        observer: F,
    ) -> Result<Array2<f64>, ManifoldError>
    where
        F: FnMut(&Progress) -> ControlFlow<()>,
    {
        Ok(self.fit_affinity_with(a, observer)?.into_embedding())
    }
    /// Embed a nonnegative, zero-diagonal, symmetric affinity matrix.
    ///
    /// Asymmetry up to rounding is accepted: each pair must satisfy
    /// `|a[i][j] - a[j][i]| <= 1e-10 * max|a|` (relative to the
    /// largest entry, so the check is independent of the affinity's units);
    /// larger asymmetry is rejected with [`ManifoldError::InvalidAffinity`].
    /// The matrix is then symmetrised as `(a + aᵀ) / 2`, and the stored
    /// affinity, degrees, Laplacian and eigensystem all use the symmetrised
    /// matrix. Exactly symmetric input is used unchanged.
    pub fn fit_affinity(
        &self,
        a: ArrayView2<'_, f64>,
    ) -> Result<SpectralEmbeddingModel, ManifoldError> {
        self.fit_affinity_observed(a, &mut Checkpoints::new(Silent))
    }

    /// [`fit_affinity`](Self::fit_affinity), calling `observer` with
    /// [`Progress`] at each checkpoint: one `Eigensolver` segment per Jacobi
    /// sweep, whose units are the sweep's pivot rows.
    ///
    /// If the observer returns `ControlFlow::Break(())`, the fit stops at that
    /// checkpoint and returns [`ManifoldError::Interrupted`]: spectral
    /// embedding has no usable partial result. With an observer that always
    /// continues, the result is bit-identical to `fit_affinity`.
    ///
    /// [`Progress`]: crate::Progress
    pub fn fit_affinity_with<F>(
        &self,
        a: ArrayView2<'_, f64>,
        observer: F,
    ) -> Result<SpectralEmbeddingModel, ManifoldError>
    where
        F: FnMut(&Progress) -> ControlFlow<()>,
    {
        self.fit_affinity_observed(a, &mut Checkpoints::new(Watch(observer)))
    }

    pub(crate) fn fit_affinity_observed<O: Observe>(
        &self,
        a: ArrayView2<'_, f64>,
        checkpoints: &mut Checkpoints<O>,
    ) -> Result<SpectralEmbeddingModel, ManifoldError> {
        let n = a.nrows();
        if n < 2 || a.ncols() != n {
            return Err(ManifoldError::InvalidAffinity);
        }
        if self.n_components == 0 || self.n_components >= n {
            return Err(ManifoldError::InvalidComponents(self.n_components));
        }
        if a.iter().any(|v| !v.is_finite()) {
            return Err(ManifoldError::NonFiniteInput);
        }
        let scale = a.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let tolerance = SYMMETRY_TOLERANCE * scale;
        let mut affinity = a.to_owned();
        for i in 0..n {
            if a[[i, i]] != 0.0 {
                return Err(ManifoldError::InvalidAffinity);
            }
            for j in 0..i {
                let (upper, lower) = (a[[j, i]], a[[i, j]]);
                if lower < 0.0 || upper < 0.0 || (lower - upper).abs() > tolerance {
                    return Err(ManifoldError::InvalidAffinity);
                }
                if lower != upper {
                    // Halve before adding so entries near f64::MAX cannot overflow.
                    let mean = 0.5 * lower + 0.5 * upper;
                    affinity[[i, j]] = mean;
                    affinity[[j, i]] = mean;
                }
            }
        }
        let a = affinity.view();
        if !connected(&affinity) {
            return Err(ManifoldError::DisconnectedGraph);
        }
        let degrees = Array1::from_iter(a.rows().into_iter().map(|row| row.sum()));
        if degrees.iter().any(|d| !d.is_finite() || *d <= 0.0) {
            return Err(ManifoldError::NumericalOverflow);
        }
        let laplacian = Array2::from_shape_fn((n, n), |(i, j)| {
            if i == j {
                1.0
            } else {
                -a[[i, j]] / degrees[i].sqrt() / degrees[j].sqrt()
            }
        });
        let (values, vectors) = symmetric_eigen_descending_observed(laplacian.clone(), checkpoints)
            .map_err(solver_error(ManifoldError::NoConvergence))?;
        // Solver sorts descending, whereas Laplacian eigenmaps need ascending.
        let eigenvalues = Array1::from_shape_fn(self.n_components, |k| values[n - 2 - k]);
        let embedding = Array2::from_shape_fn((n, self.n_components), |(i, k)| {
            vectors[[i, n - 2 - k]] / degrees[i].sqrt()
        });
        if embedding.iter().any(|v| !v.is_finite()) {
            return Err(ManifoldError::NumericalOverflow);
        }
        Ok(SpectralEmbeddingModel {
            embedding,
            eigenvalues,
            affinity,
            laplacian,
        })
    }
}
