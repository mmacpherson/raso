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
/// The result is allocated once and filled in place: each row's upper triangle
/// is written directly (rows in parallel under `parallel`), then a serial pass
/// mirrors it into the lower triangle. Peak memory is the `n x n` result alone.
///
/// Callers must pass a distance that is bitwise symmetric in its arguments;
/// every metric in this crate is.
#[cfg(any(feature = "pacmap", feature = "tsne", feature = "hdbscan"))]
pub(crate) fn symmetric_matrix<F>(n: usize, distance: F) -> Array2<f64>
where
    F: Fn(usize, usize) -> f64 + Sync,
{
    let mut matrix = Array2::<f64>::zeros((n, n));
    if n == 0 {
        return matrix;
    }
    let fill_upper = |(i, row): (usize, &mut [f64])| {
        for (j, slot) in row.iter_mut().enumerate().skip(i + 1) {
            *slot = distance(i, j);
        }
    };
    let cells = matrix
        .as_slice_mut()
        .expect("freshly allocated matrix is contiguous");

    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        cells.par_chunks_mut(n).enumerate().for_each(fill_upper);
    }
    #[cfg(not(feature = "parallel"))]
    cells.chunks_mut(n).enumerate().for_each(fill_upper);

    for i in 0..n {
        for j in (i + 1)..n {
            matrix[[j, i]] = matrix[[i, j]];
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
    #[allow(unused_imports, reason = "each test is gated on a different feature")]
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

    #[cfg(feature = "hdbscan")]
    #[test]
    fn symmetric_matrix_equals_direct_double_loop() {
        use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
        let data = ndarray::Array2::from_shape_fn((37, 5), |(i, j)| {
            ((i * 7 + j * 13) % 11) as f64 * 0.37 - (i as f64).sqrt()
        });
        let calls = AtomicUsize::new(0);
        let m = symmetric_matrix(data.nrows(), |i, j| {
            calls.fetch_add(1, AtomicOrdering::Relaxed);
            euclidean_hypot(data.row(i), data.row(j))
        });
        let n = data.nrows();
        assert_eq!(calls.into_inner(), n * (n - 1) / 2);
        let mut direct = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            for j in (i + 1)..n {
                let d = euclidean_hypot(data.row(i), data.row(j));
                direct[[i, j]] = d;
                direct[[j, i]] = d;
            }
        }
        for (a, b) in m.iter().zip(direct.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert_eq!(symmetric_matrix(0, |_, _| 1.0).dim(), (0, 0));
        assert_eq!(
            symmetric_matrix(1, |_, _| 1.0),
            Array2::<f64>::zeros((1, 1))
        );
    }

    #[cfg(feature = "pacmap")]
    #[test]
    fn nearest_first_breaks_ties_by_index() {
        let mut v = vec![(1.0, 3), (0.5, 9), (1.0, 1), (0.5, 2)];
        v.sort_by(|&a, &b| nearest_first(a, b));
        assert_eq!(v, vec![(0.5, 2), (0.5, 9), (1.0, 1), (1.0, 3)]);
    }
}
