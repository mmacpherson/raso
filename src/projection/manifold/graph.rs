use super::{ManifoldError, validate_data};
use crate::pairwise::{euclidean_hypot, nearest_first};
use crate::progress::{Checkpoints, Observe, Phase, ROW_BLOCK, Silent, Total, row_blocks};
use ndarray::{Array2, ArrayView1, ArrayView2};

/// Exact Euclidean k-nearest-neighbor graph shared by Isomap and spectral embedding.
///
/// `k` excludes self; ties break by sample index. Spectral weights are the average
/// of directed binary adjacency and its transpose. Shortest paths use the union
/// of directed distance edges. A zero-length edge between duplicates is retained.
#[derive(Debug, Clone)]
pub struct KnnGraph {
    affinity: Array2<f64>,
    edges: Array2<f64>,
}

pub(crate) fn distance(
    a: ArrayView1<'_, f64>,
    b: ArrayView1<'_, f64>,
) -> Result<f64, ManifoldError> {
    let d = euclidean_hypot(a, b);
    if d.is_finite() {
        Ok(d)
    } else {
        Err(ManifoldError::NumericalOverflow)
    }
}

pub(crate) fn connected(a: &Array2<f64>) -> bool {
    let n = a.nrows();
    let mut visited = vec![false; n];
    visited[0] = true;
    let mut stack = vec![0];
    while let Some(i) = stack.pop() {
        for j in 0..n {
            if !visited[j] && a[[i, j]] > 0.0 {
                visited[j] = true;
                stack.push(j);
            }
        }
    }
    visited.into_iter().all(|v| v)
}

impl KnnGraph {
    /// Build the graph from the `k` nearest neighbours of each row, with `k`
    /// in `1..n_samples`.
    pub fn from_data(data: ArrayView2<'_, f64>, k: usize) -> Result<Self, ManifoldError> {
        Self::from_data_observed(data, k, &mut Checkpoints::new(Silent))
    }

    /// [`from_data`](Self::from_data), reporting a `Neighbors` segment whose
    /// units are blocks of rows. A stop is [`ManifoldError::Interrupted`].
    pub(crate) fn from_data_observed<O: Observe>(
        data: ArrayView2<'_, f64>,
        k: usize,
        checkpoints: &mut Checkpoints<O>,
    ) -> Result<Self, ManifoldError> {
        validate_data(data)?;
        let n = data.nrows();
        if k == 0 || k >= n {
            return Err(ManifoldError::InvalidNeighbors);
        }
        let stopped = |_| ManifoldError::Interrupted;
        checkpoints
            .enter(Phase::Neighbors, Total::Exact(row_blocks(n)))
            .map_err(stopped)?;
        let mut directed = Array2::<f64>::zeros((n, n));
        let mut edges = Array2::from_elem((n, n), f64::INFINITY);
        for i in 0..n {
            edges[[i, i]] = 0.0;
            let mut neighbors = Vec::with_capacity(n - 1);
            for j in 0..n {
                if i != j {
                    neighbors.push((distance(data.row(i), data.row(j))?, j));
                }
            }
            neighbors.sort_by(|&a, &b| nearest_first(a, b));
            for &(dist, j) in neighbors.iter().take(k) {
                directed[[i, j]] = 1.0;
                edges[[i, j]] = dist;
                edges[[j, i]] = dist;
            }
            if (i + 1) % ROW_BLOCK == 0 || i + 1 == n {
                checkpoints.step().map_err(stopped)?;
            }
        }
        let affinity =
            Array2::from_shape_fn((n, n), |(i, j)| 0.5 * (directed[[i, j]] + directed[[j, i]]));
        Ok(Self { affinity, edges })
    }

    /// Symmetric affinity: 1 for mutual neighbours, 0.5 for one-way
    /// neighbours, 0 otherwise.
    pub fn affinity(&self) -> &Array2<f64> {
        &self.affinity
    }

    /// Floyd–Warshall shortest paths. Disconnected or unrepresentable results error.
    pub fn shortest_paths(&self) -> Result<Array2<f64>, ManifoldError> {
        self.shortest_paths_observed(&mut Checkpoints::new(Silent))
    }

    /// [`shortest_paths`](Self::shortest_paths), reporting a `ShortestPaths`
    /// segment whose units are the `n` pivots of the Floyd-Warshall sweep. A
    /// stop is [`ManifoldError::Interrupted`].
    pub(crate) fn shortest_paths_observed<O: Observe>(
        &self,
        checkpoints: &mut Checkpoints<O>,
    ) -> Result<Array2<f64>, ManifoldError> {
        if !connected(&self.affinity) {
            return Err(ManifoldError::DisconnectedGraph);
        }
        let n = self.edges.nrows();
        let mut d = self.edges.clone();
        let stopped = |_| ManifoldError::Interrupted;
        checkpoints
            .enter(Phase::ShortestPaths, Total::Exact(n))
            .map_err(stopped)?;
        for k in 0..n {
            for i in 0..n {
                for j in 0..n {
                    let candidate = d[[i, k]] + d[[k, j]];
                    if candidate < d[[i, j]] {
                        d[[i, j]] = candidate;
                    }
                }
            }
            checkpoints.step().map_err(stopped)?;
        }
        if d.iter().any(|v| !v.is_finite()) {
            return Err(ManifoldError::NumericalOverflow);
        }
        Ok(d)
    }
}
