use ndarray::{Array1, Array2, ArrayView2};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::distance::DistanceMetric;

pub fn core_distances(
    data: ArrayView2<'_, f64>,
    min_samples: usize,
    metric: DistanceMetric,
) -> Array1<f64> {
    let n = data.nrows();
    if n == 0 {
        return Array1::zeros(0);
    }
    let k = min_samples.min(n - 1).max(1);

    let compute_row = |i: usize| {
        let mut row_dists: Vec<f64> = (0..n)
            .filter(|&j| j != i)
            .map(|j| metric.distance(data.row(i), data.row(j)))
            .collect();
        row_dists.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        row_dists[k - 1]
    };

    #[cfg(feature = "parallel")]
    let dists: Vec<f64> = (0..n).into_par_iter().map(compute_row).collect();
    #[cfg(not(feature = "parallel"))]
    let dists: Vec<f64> = (0..n).map(compute_row).collect();

    Array1::from_vec(dists)
}

pub fn pairwise_distances(data: ArrayView2<'_, f64>, metric: DistanceMetric) -> Array2<f64> {
    let n = data.nrows();
    let mut dist = Array2::zeros((n, n));

    for i in 0..n {
        for j in (i + 1)..n {
            let d = metric.distance(data.row(i), data.row(j));
            dist[[i, j]] = d;
            dist[[j, i]] = d;
        }
    }
    dist
}
