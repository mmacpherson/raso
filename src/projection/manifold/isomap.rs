use super::{KnnGraph, ManifoldError, graph::distance};
use crate::Progress;
use crate::pairwise::nearest_first;
use crate::progress::{Checkpoints, Observe, Silent, Watch};
use crate::projection::mds::{Mds, MdsError};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use std::ops::ControlFlow;

/// Isomap: union kNN distance graph, exact shortest paths, classical MDS.
///
/// Components use only positive MDS modes, with zero-filled extra dimensions.
/// Disconnected graphs return an error instead of inventing intercomponent links.
/// [`IsomapModel::transform`] extends geodesic distances through the nearest
/// training neighbors and projects into the fitted axes, with the neighbor
/// count and dimensions used at fit. Normalized projection state avoids
/// subnormal eigenvalue rounding; physical spectrum diagnostics may underflow
/// at very small scales.
#[derive(Debug, Clone)]
pub struct Isomap {
    n_neighbors: usize,
    n_components: usize,
}

/// A fitted Isomap, returned by [`Isomap::fit`]: the training embedding,
/// spectrum and geodesic distances, and the state
/// [`transform`](Self::transform) needs.
#[derive(Debug, Clone)]
pub struct IsomapModel {
    n_neighbors: usize,
    normalized_embedding: Array2<f64>,
    normalized_eigenvalues: Array1<f64>,
    training: Array2<f64>,
    embedding: Array2<f64>,
    eigenvalues: Array1<f64>,
    geodesics: Array2<f64>,
    means: Array1<f64>,
    grand_mean: f64,
    scale: f64,
}
impl Default for Isomap {
    fn default() -> Self {
        Self::new()
    }
}
impl Isomap {
    /// Create an Isomap with 5 neighbours and 2 components.
    pub fn new() -> Self {
        Self {
            n_neighbors: 5,
            n_components: 2,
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
    /// Build the neighbour graph, compute geodesic distances and embed them
    /// by classical MDS.
    pub fn fit(&self, data: ArrayView2<'_, f64>) -> Result<IsomapModel, ManifoldError> {
        self.fit_observed(data, &mut Checkpoints::new(Silent))
    }

    /// [`fit`](Self::fit), calling `observer` with [`Progress`] at
    /// each checkpoint: a `Neighbors` segment for the neighbour graph in blocks
    /// of rows, a `ShortestPaths` segment whose units are the pivots of the shortest-path sweep, then one `Eigensolver` segment per Jacobi sweep, whose units are the sweep's pivot rows.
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
    ) -> Result<IsomapModel, ManifoldError>
    where
        F: FnMut(&Progress) -> ControlFlow<()>,
    {
        self.fit_observed(data, &mut Checkpoints::new(Watch(observer)))
    }

    pub(crate) fn fit_observed<O: Observe>(
        &self,
        data: ArrayView2<'_, f64>,
        checkpoints: &mut Checkpoints<O>,
    ) -> Result<IsomapModel, ManifoldError> {
        if self.n_components == 0 || self.n_components > data.nrows() {
            return Err(ManifoldError::InvalidComponents(self.n_components));
        }
        let graph = KnnGraph::from_data_observed(data, self.n_neighbors, checkpoints)?;
        let distances = graph.shortest_paths_observed(checkpoints)?;
        let largest = distances.iter().copied().fold(0.0_f64, f64::max);
        let scale = if largest > 0.0 { largest } else { 1.0 };
        let normalized_distances = distances.mapv(|v| v / scale);
        // A stop inside the nested MDS is this fit's stop, not an MDS error.
        let mds = Mds::new()
            .n_components(self.n_components)
            .fit_distances_observed(normalized_distances.view(), checkpoints)
            .map_err(|error| match error {
                MdsError::Interrupted => ManifoldError::Interrupted,
                error => ManifoldError::from(error),
            })?;
        let normalized_eigenvalues = mds.eigenvalues().clone();
        let normalized_embedding = mds.into_embedding();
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
        Ok(IsomapModel {
            n_neighbors: self.n_neighbors,
            normalized_embedding,
            normalized_eigenvalues,
            training: data.to_owned(),
            embedding,
            eigenvalues,
            geodesics: distances,
            means,
            grand_mean,
            scale,
        })
    }
    /// Fit and return the training embedding: [`fit`](Self::fit) followed by
    /// [`IsomapModel::into_embedding`].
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
}

impl IsomapModel {
    /// Training embedding, shape `(n_samples, n_components)`.
    pub fn embedding(&self) -> &Array2<f64> {
        &self.embedding
    }
    /// Full classical-MDS spectrum, including negative modes, in descending order.
    pub fn eigenvalues(&self) -> &Array1<f64> {
        &self.eigenvalues
    }
    /// Shortest-path distances between training samples, shape
    /// `(n_samples, n_samples)`.
    pub fn geodesic_distances(&self) -> &Array2<f64> {
        &self.geodesics
    }
    /// The training embedding, consuming the model.
    pub fn into_embedding(self) -> Array2<f64> {
        self.embedding
    }
    /// Embed new rows. Geodesic distances to the training samples are
    /// extended through each row's `n_neighbors` nearest training samples (the
    /// count used at fit time) and projected onto the fitted MDS axes.
    pub fn transform(&self, data: ArrayView2<'_, f64>) -> Result<Array2<f64>, ManifoldError> {
        let train = &self.training;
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
        let embedding = &self.normalized_embedding;
        let eigenvalues = &self.normalized_eigenvalues;
        let fitted_components = embedding.ncols();
        let means = &self.means;
        let mut result = Array2::<f64>::zeros((data.nrows(), fitted_components));
        let cutoff = 64.0 * f64::EPSILON * n as f64 * eigenvalues[0].max(0.0);
        for i in 0..data.nrows() {
            let squared = self.extended_squared_geodesics(data.row(i))?;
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

    /// Squared geodesic distances, divided by the fit's scale, from a new row
    /// to every training sample: the shortest path through one of the row's
    /// `n_neighbors` nearest training samples (Euclidean step, then the
    /// training geodesic).
    fn extended_squared_geodesics(
        &self,
        row: ArrayView1<'_, f64>,
    ) -> Result<Vec<f64>, ManifoldError> {
        let n = self.training.nrows();
        let mut neighbors = Vec::with_capacity(n);
        for j in 0..n {
            neighbors.push((distance(row, self.training.row(j))?, j));
        }
        neighbors.sort_by(|&a, &b| nearest_first(a, b));
        let squared = (0..n)
            .map(|j| {
                let d = neighbors
                    .iter()
                    .take(self.n_neighbors)
                    .map(|(v, k)| v + self.geodesics[[*k, j]])
                    .fold(f64::INFINITY, f64::min);
                (d / self.scale).powi(2)
            })
            .collect();
        Ok(squared)
    }
}

#[cfg(test)]
mod step_tests {
    use super::*;
    use ndarray::array;

    /// Training samples on a line at 0, 1, 3, 6, where geodesics are plain
    /// distances. A new row reaches sample j through one of its nearest
    /// training samples k: |row - x_k| + |x_k - x_j|.
    fn extended(neighbors: usize, row: f64) -> Vec<f64> {
        let x = array![[0.0], [1.0], [3.0], [6.0]];
        let model = Isomap::new()
            .n_neighbors(neighbors)
            .n_components(1)
            .fit(x.view())
            .unwrap();
        model
            .extended_squared_geodesics(array![row].view())
            .unwrap()
            .into_iter()
            .map(|v| v.sqrt() * model.scale)
            .collect()
    }

    fn close(actual: &[f64], expected: [f64; 4]) {
        assert_eq!(actual.len(), 4);
        for (a, e) in actual.iter().zip(expected) {
            assert!((a - e).abs() < 1e-12, "{actual:?} against {expected:?}");
        }
    }

    #[test]
    fn a_new_row_takes_the_shortest_route_through_its_neighbours() {
        // Neighbours of 2 are the samples at 1 and 3.
        close(&extended(2, 2.0), [2.0, 1.0, 1.0, 4.0]);
    }

    #[test]
    fn only_the_nearest_training_samples_are_entry_points() {
        close(&extended(1, -1.0), [1.0, 2.0, 4.0, 7.0]);
    }
}
