use ndarray::{Array1, Array2, ArrayView2};

use super::distance::{DistanceMetric, metric_distance};

/// Distance from each sample to its `min_samples`-th nearest other sample,
/// read from the full pairwise matrix (clamped to `1..=n-1`).
pub(crate) fn core_distances(dist: &Array2<f64>, min_samples: usize) -> Array1<f64> {
    let n = dist.nrows();
    if n == 0 {
        return Array1::zeros(0);
    }
    let k = min_samples.min(n - 1).max(1);
    Array1::from_iter(dist.rows().into_iter().enumerate().map(|(i, row)| {
        let mut row_dists: Vec<f64> = row
            .iter()
            .enumerate()
            .filter(|&(j, _)| j != i)
            .map(|(_, &d)| d)
            .collect();
        row_dists.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        row_dists[k - 1]
    }))
}

pub(crate) fn pairwise_distances<O: crate::progress::Observe>(
    data: ArrayView2<'_, f64>,
    metric: DistanceMetric,
    checkpoints: &mut crate::progress::Checkpoints<O>,
) -> Result<Array2<f64>, crate::progress::Halt> {
    crate::pairwise::symmetric_matrix_observed(
        data.nrows(),
        |i, j| metric_distance(metric, data.row(i), data.row(j)),
        checkpoints,
    )
}
