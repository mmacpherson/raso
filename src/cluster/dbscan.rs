//! Exact fixed-radius density clustering.
use super::{ClusterError, DistanceMetric, common::validate_data};
use ndarray::{Array1, ArrayView2};

/// DBSCAN with closed radius neighborhoods, including the point itself.
/// Border points shared by clusters belong to the first discovered cluster.
#[derive(Debug, Clone)]
pub struct Dbscan {
    eps: f64,
    min_samples: usize,
    metric: DistanceMetric,
    labels: Option<Array1<i32>>,
    core_sample_indices: Option<Array1<usize>>,
}
impl Default for Dbscan {
    fn default() -> Self {
        Self {
            eps: 0.5,
            min_samples: 5,
            metric: DistanceMetric::Euclidean,
            labels: None,
            core_sample_indices: None,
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
    /// Cluster index of each training sample, numbered from 0; -1 marks
    /// noise. `None` before fitting.
    pub fn labels(&self) -> Option<&Array1<i32>> {
        self.labels.as_ref()
    }
    /// Indices of the core samples, in ascending order. `None` before
    /// fitting.
    pub fn core_sample_indices(&self) -> Option<&Array1<usize>> {
        self.core_sample_indices.as_ref()
    }

    /// Fit in O(n² d) time and O(n²) worst-case neighborhood storage.
    pub fn fit(&mut self, data: ArrayView2<'_, f64>) -> Result<&mut Self, ClusterError> {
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
        let mut neighbors: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
        for i in 0..n {
            for j in i + 1..n {
                if self.metric.distance(data.row(i), data.row(j))? <= self.eps {
                    neighbors[i].push(j);
                    neighbors[j].push(i);
                }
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
        for seed in 0..n {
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
        self.labels = Some(labels);
        self.core_sample_indices = Some(Array1::from_iter((0..n).filter(|&i| core[i])));
        Ok(self)
    }
    /// Fit to `data` and return the cluster index of each sample (-1 for
    /// noise).
    pub fn fit_predict(&mut self, data: ArrayView2<'_, f64>) -> Result<Array1<i32>, ClusterError> {
        self.fit(data)?;
        Ok(self.labels.as_ref().expect("fit populated labels").clone())
    }
}
