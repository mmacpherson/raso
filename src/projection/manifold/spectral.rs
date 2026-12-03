use super::{KnnGraph, ManifoldError, graph::connected};
use crate::linalg::symmetric_eigen_descending;
use ndarray::{Array1, Array2, ArrayView2};

/// Normalized-Laplacian Eigenmaps with a deterministic dense eigensolver.
///
/// Returns `D^-1/2 u` for the smallest nontrivial eigenvectors of
/// `I-D^-1/2 W D^-1/2`. Columns are D-orthonormal, not Euclidean-normalized.
/// Self edges are excluded. The connected graph's trivial eigenvector is dropped.
/// Eigenvector signs and bases within repeated eigenspaces are arbitrary.
#[derive(Debug, Clone)]
pub struct SpectralEmbedding {
    n_neighbors: usize,
    n_components: usize,
    embedding: Option<Array2<f64>>,
    eigenvalues: Option<Array1<f64>>,
    affinity: Option<Array2<f64>>,
    laplacian: Option<Array2<f64>>,
}

impl Default for SpectralEmbedding {
    fn default() -> Self {
        Self::new()
    }
}
impl SpectralEmbedding {
    pub fn new() -> Self {
        Self {
            n_neighbors: 5,
            n_components: 2,
            embedding: None,
            eigenvalues: None,
            affinity: None,
            laplacian: None,
        }
    }
    pub fn n_neighbors(mut self, k: usize) -> Self {
        self.n_neighbors = k;
        self
    }
    pub fn n_components(mut self, k: usize) -> Self {
        self.n_components = k;
        self
    }
    pub fn embedding(&self) -> Option<&Array2<f64>> {
        self.embedding.as_ref()
    }
    /// Selected nontrivial Laplacian eigenvalues in ascending order.
    pub fn eigenvalues(&self) -> Option<&Array1<f64>> {
        self.eigenvalues.as_ref()
    }
    pub fn affinity(&self) -> Option<&Array2<f64>> {
        self.affinity.as_ref()
    }
    pub fn normalized_laplacian(&self) -> Option<&Array2<f64>> {
        self.laplacian.as_ref()
    }
    pub fn fit(&mut self, data: ArrayView2<'_, f64>) -> Result<&mut Self, ManifoldError> {
        self.fit_transform(data)?;
        Ok(self)
    }
    pub fn fit_transform(
        &mut self,
        data: ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, ManifoldError> {
        let graph = KnnGraph::from_data(data, self.n_neighbors)?;
        self.fit_transform_affinity(graph.affinity().view())
    }
    /// Embed a nonnegative symmetric zero-diagonal affinity matrix.
    /// Failed fits preserve the previous successful fitted state.
    pub fn fit_transform_affinity(
        &mut self,
        a: ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, ManifoldError> {
        let n = a.nrows();
        if n < 2 || a.ncols() != n {
            return Err(ManifoldError::InvalidAffinity);
        }
        if self.n_components == 0 || self.n_components >= n {
            return Err(ManifoldError::InvalidComponents);
        }
        if a.iter().any(|v| !v.is_finite()) {
            return Err(ManifoldError::NonFiniteInput);
        }
        for i in 0..n {
            if a[[i, i]] != 0.0 {
                return Err(ManifoldError::InvalidAffinity);
            }
            for j in 0..i {
                if a[[i, j]] < 0.0 || a[[j, i]] < 0.0 || a[[i, j]] != a[[j, i]] {
                    return Err(ManifoldError::InvalidAffinity);
                }
            }
        }
        let affinity = a.to_owned();
        if !connected(&affinity) {
            return Err(ManifoldError::DisconnectedGraph);
        }
        let degrees = Array1::from_iter(a.rows().into_iter().map(|row| row.sum()));
        if degrees.iter().any(|d| !d.is_finite() || *d <= 0.0) {
            return Err(ManifoldError::NumericalRange);
        }
        let laplacian = Array2::from_shape_fn((n, n), |(i, j)| {
            if i == j {
                1.0
            } else {
                -a[[i, j]] / degrees[i].sqrt() / degrees[j].sqrt()
            }
        });
        let (values, vectors) = symmetric_eigen_descending(laplacian.clone())
            .map_err(|_| ManifoldError::NoConvergence)?;
        // Solver sorts descending, whereas Laplacian eigenmaps need ascending.
        let eigenvalues = Array1::from_shape_fn(self.n_components, |k| values[n - 2 - k]);
        let embedding = Array2::from_shape_fn((n, self.n_components), |(i, k)| {
            vectors[[i, n - 2 - k]] / degrees[i].sqrt()
        });
        if embedding.iter().any(|v| !v.is_finite()) {
            return Err(ManifoldError::NumericalRange);
        }
        self.embedding = Some(embedding.clone());
        self.eigenvalues = Some(eigenvalues);
        self.affinity = Some(affinity);
        self.laplacian = Some(laplacian);
        Ok(embedding)
    }
}
