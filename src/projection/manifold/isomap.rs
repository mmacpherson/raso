use super::{KnnGraph, ManifoldError, graph::distance};
use crate::pairwise::nearest_first;
use crate::projection::mds::Mds;
use ndarray::{Array1, Array2, ArrayView2};

/// Isomap: union kNN distance graph, exact shortest paths, classical MDS.
///
/// Components use only positive MDS modes, with zero-filled extra dimensions.
/// Disconnected graphs return an error instead of inventing intercomponent links.
/// Failed fits preserve the previous successful fit. Transform extends geodesic
/// distances through the nearest training neighbors and projects into fitted axes.
/// Builder changes affect the next fit only; transform retains fitted dimensions
/// and neighbor count. Normalized projection state avoids subnormal eigenvalue
/// rounding; physical spectrum diagnostics may underflow at very small scales.
#[derive(Debug, Clone)]
pub struct Isomap {
    n_neighbors: usize,
    n_components: usize,
    fitted_neighbors: usize,
    normalized_embedding: Option<Array2<f64>>,
    normalized_eigenvalues: Option<Array1<f64>>,
    training: Option<Array2<f64>>,
    embedding: Option<Array2<f64>>,
    eigenvalues: Option<Array1<f64>>,
    geodesics: Option<Array2<f64>>,
    means: Option<Array1<f64>>,
    grand_mean: f64,
    scale: f64,
}
impl Default for Isomap {
    fn default() -> Self {
        Self::new()
    }
}
impl Isomap {
    /// Create an unfitted model with 5 neighbours and 2 components.
    pub fn new() -> Self {
        Self {
            n_neighbors: 5,
            n_components: 2,
            fitted_neighbors: 0,
            normalized_embedding: None,
            normalized_eigenvalues: None,
            training: None,
            embedding: None,
            eigenvalues: None,
            geodesics: None,
            means: None,
            grand_mean: 0.0,
            scale: 1.0,
        }
    }
    /// Number of nearest neighbours of each point, excluding the point
    /// itself. This has the same meaning as scikit-learn's `Isomap`
    /// `n_neighbors`: the same value gives the same neighbourhood graph.
    #[must_use]
    pub fn n_neighbors(mut self, k: usize) -> Self {
        self.n_neighbors = k;
        self
    }
    /// Set the number of output dimensions (default 2), in `1..=n_samples`.
    #[must_use]
    pub fn n_components(mut self, k: usize) -> Self {
        self.n_components = k;
        self
    }
    /// Training embedding, shape `(n_samples, n_components)`; `None` before a
    /// successful fit.
    pub fn embedding(&self) -> Option<&Array2<f64>> {
        self.embedding.as_ref()
    }
    /// Full classical-MDS spectrum, including negative modes, in descending order.
    /// `None` before fitting.
    pub fn eigenvalues(&self) -> Option<&Array1<f64>> {
        self.eigenvalues.as_ref()
    }
    /// Shortest-path distances between training samples, shape
    /// `(n_samples, n_samples)`. `None` before fitting.
    pub fn geodesic_distances(&self) -> Option<&Array2<f64>> {
        self.geodesics.as_ref()
    }
    /// Fit the model; see [`fit_transform`](Self::fit_transform).
    pub fn fit(&mut self, data: ArrayView2<'_, f64>) -> Result<&mut Self, ManifoldError> {
        self.fit_transform(data)?;
        Ok(self)
    }
    /// Build the neighbour graph, compute geodesic distances, embed them by
    /// classical MDS and return the training embedding.
    pub fn fit_transform(
        &mut self,
        data: ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, ManifoldError> {
        if self.n_components == 0 || self.n_components > data.nrows() {
            return Err(ManifoldError::InvalidComponents(self.n_components));
        }
        let graph = KnnGraph::from_data(data, self.n_neighbors)?;
        let distances = graph.shortest_paths()?;
        let largest = distances.iter().copied().fold(0.0_f64, f64::max);
        let scale = if largest > 0.0 { largest } else { 1.0 };
        let normalized_distances = distances.mapv(|v| v / scale);
        let mut mds = Mds::new().n_components(self.n_components);
        let normalized_embedding = mds.fit_transform_distances(normalized_distances.view())?;
        let normalized_eigenvalues = mds
            .eigenvalues()
            .expect("successful MDS stores spectrum")
            .clone();
        let embedding = normalized_embedding.mapv(|v| v * scale);
        // Physical diagnostics may be subnormal; transform must retain the
        // unrounded normalized spectrum instead of reconstructing it from them.
        let eigenvalues = normalized_eigenvalues.mapv(|v| (v * scale) * scale);
        if embedding
            .iter()
            .chain(eigenvalues.iter())
            .any(|v| !v.is_finite())
        {
            return Err(ManifoldError::NumericalOverflow);
        }
        let means =
            Array1::from_iter(distances.rows().into_iter().map(|row| {
                row.iter().map(|d| (d / scale).powi(2)).sum::<f64>() / data.nrows() as f64
            }));
        let grand_mean = means.sum() / data.nrows() as f64;
        self.fitted_neighbors = self.n_neighbors;
        self.normalized_embedding = Some(normalized_embedding);
        self.normalized_eigenvalues = Some(normalized_eigenvalues);
        self.training = Some(data.to_owned());
        self.embedding = Some(embedding.clone());
        self.eigenvalues = Some(eigenvalues);
        self.geodesics = Some(distances);
        self.means = Some(means);
        self.grand_mean = grand_mean;
        self.scale = scale;
        Ok(embedding)
    }
    /// Embed new rows. Geodesic distances to the training samples are
    /// extended through each row's `n_neighbors` nearest training samples (the
    /// count used at fit time) and projected onto the fitted MDS axes.
    pub fn transform(&self, data: ArrayView2<'_, f64>) -> Result<Array2<f64>, ManifoldError> {
        let train = self.training.as_ref().ok_or(ManifoldError::NotFitted)?;
        if data.ncols() != train.ncols() {
            return Err(ManifoldError::FeatureMismatch {
                expected: train.ncols(),
                got: data.ncols(),
            });
        }
        if data.iter().any(|v| !v.is_finite()) {
            return Err(ManifoldError::NonFiniteInput);
        }
        let n = train.nrows();
        let distances = self.geodesics.as_ref().expect("set with training by fit");
        let embedding = self
            .normalized_embedding
            .as_ref()
            .expect("set with training by fit");
        let eigenvalues = self
            .normalized_eigenvalues
            .as_ref()
            .expect("set with training by fit");
        let fitted_components = embedding.ncols();
        let means = self.means.as_ref().expect("set with training by fit");
        let mut result = Array2::<f64>::zeros((data.nrows(), fitted_components));
        let cutoff = 64.0 * f64::EPSILON * n as f64 * eigenvalues[0].max(0.0);
        for i in 0..data.nrows() {
            let mut neighbors = Vec::with_capacity(n);
            for j in 0..n {
                neighbors.push((distance(data.row(i), train.row(j))?, j));
            }
            neighbors.sort_by(|&a, &b| nearest_first(a, b));
            let mut squared = vec![0.0; n];
            for j in 0..n {
                let d = neighbors
                    .iter()
                    .take(self.fitted_neighbors)
                    .map(|(v, k)| v + distances[[*k, j]])
                    .fold(f64::INFINITY, f64::min);
                squared[j] = (d / self.scale).powi(2);
            }
            if squared.iter().any(|v| !v.is_finite()) {
                return Err(ManifoldError::NumericalOverflow);
            }
            let mean = squared.iter().sum::<f64>() / n as f64;
            for k in 0..fitted_components {
                if eigenvalues[k] > cutoff {
                    let value = (0..n)
                        .map(|j| {
                            -0.5 * (squared[j] - mean - means[j] + self.grand_mean)
                                * embedding[[j, k]]
                        })
                        .sum::<f64>();
                    result[[i, k]] = value / eigenvalues[k] * self.scale;
                }
            }
        }
        if result.iter().any(|v| !v.is_finite()) {
            return Err(ManifoldError::NumericalOverflow);
        }
        Ok(result)
    }
}
