//! Exact fixed-radius density clustering.
use super::{ClusterError, DistanceMetric, common::validate_data};
use crate::Progress;
use crate::progress::{Checkpoints, Observe, Phase, ROW_BLOCK, Silent, Total, Watch, row_blocks};
use ndarray::{Array1, ArrayView2};
use std::ops::ControlFlow;

/// DBSCAN with closed radius neighborhoods, including the point itself.
/// Border points shared by clusters belong to the first discovered cluster.
#[derive(Debug, Clone)]
pub struct Dbscan {
    eps: f64,
    min_samples: usize,
    metric: DistanceMetric,
}

/// A fitted DBSCAN clustering, returned by [`Dbscan::fit`]: the labels and
/// core samples. DBSCAN defines no prediction for new samples.
#[derive(Debug, Clone)]
pub struct DbscanModel {
    labels: Array1<i32>,
    core_sample_indices: Array1<usize>,
}

impl DbscanModel {
    /// Cluster index of each training sample, numbered from 0; -1 marks
    /// noise.
    pub fn labels(&self) -> &Array1<i32> {
        &self.labels
    }
    /// Indices of the core samples, in ascending order.
    pub fn core_sample_indices(&self) -> &Array1<usize> {
        &self.core_sample_indices
    }
    /// The cluster labels, consuming the model.
    pub fn into_labels(self) -> Array1<i32> {
        self.labels
    }
}
impl Default for Dbscan {
    fn default() -> Self {
        Self {
            eps: 0.5,
            min_samples: 5,
            metric: DistanceMetric::Euclidean,
        }
    }
}
impl Dbscan {
    /// Create a DBSCAN clusterer with the default parameters.
    pub fn new() -> Self {
        Self::default()
    }
    /// Neighbourhood radius (default 0.5). Points at distance at most `eps`
    /// are neighbours. Must be finite and positive.
    #[must_use]
    pub fn eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }
    /// Minimum number of points within `eps` for a core point, **including
    /// the point itself**, as in scikit-learn's `DBSCAN` (same value, same
    /// meaning). Note that HDBSCAN's `min_samples` excludes the point.
    #[must_use]
    pub fn min_samples(mut self, min_samples: usize) -> Self {
        self.min_samples = min_samples;
        self
    }
    /// Distance metric (default Euclidean). Under cosine distance a zero
    /// vector is at distance 1 from any nonzero vector and 0 from another
    /// zero vector; see [`DistanceMetric`].
    #[must_use]
    pub fn metric(mut self, metric: DistanceMetric) -> Self {
        self.metric = metric;
        self
    }
    /// Fit in O(n² d) time and O(n²) worst-case neighborhood storage.
    pub fn fit(&self, data: ArrayView2<'_, f64>) -> Result<DbscanModel, ClusterError> {
        self.fit_observed(data, &mut Checkpoints::new(Silent))
    }

    /// [`fit`](Self::fit), calling `observer` with [`Progress`] at
    /// each checkpoint: a `Neighbors` segment for the neighbourhoods in blocks of rows, then an `Expansion` segment whose units are the points taken as seeds.
    ///
    /// If the observer returns `ControlFlow::Break(())`, the fit stops at that
    /// checkpoint and returns [`ClusterError::Interrupted`]: this estimator has no
    /// usable partial result. With an observer that always continues, the
    /// result is bit-identical to `fit`.
    ///
    /// [`Progress`]: crate::Progress
    pub fn fit_with<F>(
        &self,
        data: ArrayView2<'_, f64>,
        observer: F,
    ) -> Result<DbscanModel, ClusterError>
    where
        F: FnMut(&Progress) -> ControlFlow<()>,
    {
        self.fit_observed(data, &mut Checkpoints::new(Watch(observer)))
    }

    pub(crate) fn fit_observed<O: Observe>(
        &self,
        data: ArrayView2<'_, f64>,
        checkpoints: &mut Checkpoints<O>,
    ) -> Result<DbscanModel, ClusterError> {
        validate_data(data)?;
        if !self.eps.is_finite() || self.eps <= 0. {
            return Err(ClusterError::InvalidParameter(
                "eps must be finite and positive",
            ));
        }
        if self.min_samples == 0 {
            return Err(ClusterError::InvalidParameter(
                "min_samples must be positive",
            ));
        }
        let n = data.nrows();
        if n > i32::MAX as usize {
            return Err(ClusterError::InvalidInput(
                "too many samples for i32 labels",
            ));
        }
        let stopped = |_| ClusterError::Interrupted;
        let mut neighbors: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
        checkpoints
            .enter(Phase::Neighbors, Total::Exact(row_blocks(n)))
            .map_err(stopped)?;
        for i in 0..n {
            for j in i + 1..n {
                if self.metric.distance(data.row(i), data.row(j))? <= self.eps {
                    neighbors[i].push(j);
                    neighbors[j].push(i);
                }
            }
            if (i + 1) % ROW_BLOCK == 0 || i + 1 == n {
                checkpoints.step().map_err(stopped)?;
            }
        }
        let core: Vec<bool> = neighbors
            .iter()
            .map(|row| row.len() >= self.min_samples)
            .collect();
        let mut labels = Array1::from_elem(n, -1);
        let mut visited = vec![false; n];
        let mut queued = vec![false; n];
        let mut cluster = 0i32;
        checkpoints
            .enter(Phase::Expansion, Total::Exact(n))
            .map_err(stopped)?;
        for seed in 0..n {
            if seed > 0 {
                checkpoints.step().map_err(stopped)?;
            }
            if visited[seed] {
                continue;
            }
            visited[seed] = true;
            if !core[seed] {
                continue;
            }
            labels[seed] = cluster;
            let mut queue = vec![seed];
            queued[seed] = true;
            let mut cursor = 0;
            while cursor < queue.len() {
                let point = queue[cursor];
                cursor += 1;
                // Only core points extend density reachability. Previously visited
                // noise points can still become border points of this cluster.
                if core[point] {
                    for &other in &neighbors[point] {
                        if !queued[other] && (!visited[other] || labels[other] == -1) {
                            queued[other] = true;
                            queue.push(other);
                        }
                    }
                }
                visited[point] = true;
                if labels[point] == -1 {
                    labels[point] = cluster;
                }
            }
            cluster += 1;
        }
        if n > 0 {
            checkpoints.step().map_err(stopped)?;
        }
        Ok(DbscanModel {
            labels,
            core_sample_indices: Array1::from_iter((0..n).filter(|&i| core[i])),
        })
    }
    /// Fit to `data` and return the cluster index of each sample (-1 for
    /// noise): [`fit`](Self::fit) followed by [`DbscanModel::into_labels`].
    pub fn fit_predict(&self, data: ArrayView2<'_, f64>) -> Result<Array1<i32>, ClusterError> {
        Ok(self.fit(data)?.into_labels())
    }

    /// [`fit_predict`](Self::fit_predict) with an observer, as
    /// [`fit_with`](Self::fit_with).
    pub fn fit_predict_with<F>(
        &self,
        data: ArrayView2<'_, f64>,
        observer: F,
    ) -> Result<Array1<i32>, ClusterError>
    where
        F: FnMut(&Progress) -> ControlFlow<()>,
    {
        Ok(self.fit_with(data, observer)?.into_labels())
    }
}
