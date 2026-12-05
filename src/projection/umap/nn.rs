use ndarray::{Array2, ArrayView2};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::distance::{DistanceMetric, metric_distance};
use crate::progress::{
    Checkpoints, Halt, Observe, Phase, Silent, Total, in_row_blocks, row_blocks,
};

/// Nearest-neighbor index for the input dataset.
#[derive(Debug)]
pub struct NnIndex {
    /// (n_samples, k) indices of the k nearest neighbors per point.
    pub indices: Array2<usize>,
    /// (n_samples, k) distances to those neighbors.
    pub distances: Array2<f64>,
}

/// Build the exact k-nearest-neighbor graph using brute-force pairwise distances.
pub fn knn_search(data: ArrayView2<'_, f64>, k: usize, metric: DistanceMetric) -> NnIndex {
    match knn_search_observed(data, k, metric, &mut Checkpoints::new(Silent)) {
        Ok(index) => index,
        Err(Halt) => unreachable!("no observer, no stop"),
    }
}

/// [`knn_search`], reporting a `Neighbors` segment whose units are blocks of
/// rows; each row's search is unchanged, so the result is bit-identical.
pub(crate) fn knn_search_observed<O: Observe>(
    data: ArrayView2<'_, f64>,
    k: usize,
    metric: DistanceMetric,
    checkpoints: &mut Checkpoints<O>,
) -> Result<NnIndex, Halt> {
    let n = data.nrows();
    checkpoints.enter(Phase::Neighbors, Total::Exact(row_blocks(n)))?;
    let compute_row = |i: usize| {
        let row_i = data.row(i);
        let mut dists: Vec<(usize, f64)> = (0..n)
            .filter(|&j| j != i)
            .map(|j| (j, metric_distance(metric, row_i, data.row(j))))
            .collect();
        dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        dists.truncate(k);
        let (idx, dist): (Vec<_>, Vec<_>) = dists.into_iter().unzip();
        (idx, dist)
    };

    let mut results: Vec<(Vec<usize>, Vec<f64>)> = Vec::with_capacity(n);
    in_row_blocks(checkpoints, n, |rows| {
        #[cfg(feature = "parallel")]
        results.par_extend(rows.into_par_iter().map(compute_row));
        #[cfg(not(feature = "parallel"))]
        results.extend(rows.map(compute_row));
    })?;

    let mut indices = Array2::zeros((n, k));
    let mut distances = Array2::zeros((n, k));
    for (i, (idx, dist)) in results.into_iter().enumerate() {
        for j in 0..k {
            indices[[i, j]] = idx[j];
            distances[[i, j]] = dist[j];
        }
    }
    Ok(NnIndex { indices, distances })
}
