//! Exact distance helpers shared by several algorithms.
//!
//! Each helper reproduces, bit for bit, the arithmetic of the per-algorithm code
//! it replaced. Algorithms whose numerics or tie-breaking differ keep their own
//! code rather than being forced onto these.

#[cfg(any(feature = "pacmap", feature = "tsne", feature = "hdbscan"))]
use ndarray::Array2;
#[cfg(any(
    feature = "spectral",
    feature = "isomap",
    feature = "pacmap",
    feature = "tsne",
    feature = "kmeans",
    feature = "dbscan",
    feature = "agglomerative",
    feature = "umap",
    feature = "hdbscan"
))]
use ndarray::ArrayView1;
#[cfg(any(feature = "spectral", feature = "isomap", feature = "pacmap"))]
use std::cmp::Ordering;

/// Euclidean distance accumulated with `hypot`, which cannot overflow or
/// underflow in intermediate squares for any finite coordinates.
#[cfg(any(
    feature = "spectral",
    feature = "isomap",
    feature = "pacmap",
    feature = "tsne",
    feature = "kmeans",
    feature = "dbscan",
    feature = "agglomerative",
    feature = "umap",
    feature = "hdbscan"
))]
pub(crate) fn euclidean_hypot(a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>) -> f64 {
    a.iter()
        .zip(b.iter())
        .fold(0.0_f64, |acc, (&x, &y)| acc.hypot(x - y))
}

/// Dense symmetric `n x n` matrix with a zero diagonal and `distance(i, j)`
/// evaluated once per unordered pair (`i < j`), then mirrored.
///
/// Callers must pass a distance that is bitwise symmetric in its arguments;
/// every metric in this crate is. Rows run in parallel under `parallel`.
#[cfg(any(feature = "pacmap", feature = "tsne", feature = "hdbscan"))]
pub(crate) fn symmetric_matrix<F>(n: usize, distance: F) -> Array2<f64>
where
    F: Fn(usize, usize) -> f64 + Sync,
{
    let upper_row = |i: usize| ((i + 1)..n).map(|j| distance(i, j)).collect::<Vec<f64>>();

    #[cfg(feature = "parallel")]
    let rows: Vec<Vec<f64>> = {
        use rayon::prelude::*;
        (0..n).into_par_iter().map(upper_row).collect()
    };
    #[cfg(not(feature = "parallel"))]
    let rows: Vec<Vec<f64>> = (0..n).map(upper_row).collect();

    let mut matrix = Array2::zeros((n, n));
    for (i, row) in rows.into_iter().enumerate() {
        for (offset, d) in row.into_iter().enumerate() {
            let j = i + 1 + offset;
            matrix[[i, j]] = d;
            matrix[[j, i]] = d;
        }
    }
    matrix
}

/// Total order for `(distance, index)` neighbor candidates: nearer first,
/// ties broken by ascending index. Uses `total_cmp`, so it never panics.
#[cfg(any(feature = "spectral", feature = "isomap", feature = "pacmap"))]
pub(crate) fn nearest_first(a: (f64, usize), b: (f64, usize)) -> Ordering {
    a.0.total_cmp(&b.0).then(a.1.cmp(&b.1))
}

#[cfg(test)]
mod tests {
    #[allow(unused_imports)] // each test is gated on a different feature
    use super::*;

    #[cfg(feature = "tsne")]
    #[test]
    fn euclidean_hypot_survives_extreme_coordinates() {
        let a = ndarray::array![3e200, 0.0];
        let b = ndarray::array![0.0, 4e200];
        let d = euclidean_hypot(a.view(), b.view());
        assert!(d.is_finite() && (d / 5e200 - 1.0).abs() < 1e-15);
    }

    #[cfg(feature = "hdbscan")]
    #[test]
    fn symmetric_matrix_mirrors_upper_triangle() {
        let m = symmetric_matrix(4, |i, j| (10 * i + j) as f64);
        for i in 0..4 {
            assert_eq!(m[[i, i]], 0.0);
            for j in (i + 1)..4 {
                assert_eq!(m[[i, j]], (10 * i + j) as f64);
                assert_eq!(m[[j, i]], m[[i, j]]);
            }
        }
    }

    #[cfg(feature = "pacmap")]
    #[test]
    fn nearest_first_breaks_ties_by_index() {
        let mut v = vec![(1.0, 3), (0.5, 9), (1.0, 1), (0.5, 2)];
        v.sort_by(|&a, &b| nearest_first(a, b));
        assert_eq!(v, vec![(0.5, 2), (0.5, 9), (1.0, 1), (1.0, 3)]);
    }
}
