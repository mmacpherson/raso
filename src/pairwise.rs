//! Exact distance helpers shared by several algorithms.
//!
//! Each helper reproduces, bit for bit, the arithmetic of the per-algorithm code
//! it replaced. Algorithms whose numerics or tie-breaking differ keep their own
//! code rather than being forced onto these.

use ndarray::Array2;
use ndarray::ArrayView1;
use std::cmp::Ordering;

#[cfg(test)]
use crate::progress::Silent;
use crate::progress::{Checkpoints, Halt, Observe, Phase, Total, in_row_blocks, row_blocks};

/// Euclidean distance accumulated with `hypot`, which cannot overflow or
/// underflow in intermediate squares for any finite coordinates.
#[inline]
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
#[cfg(test)]
pub(crate) fn symmetric_matrix<F>(n: usize, distance: F) -> Array2<f64>
where
    F: Fn(usize, usize) -> f64 + Sync,
{
    match symmetric_matrix_observed(n, distance, &mut Checkpoints::new(Silent)) {
        Ok(matrix) => matrix,
        Err(Halt) => unreachable!("no observer, no stop"),
    }
}

/// [`symmetric_matrix`], reporting a `Neighbors` segment whose units are
/// blocks of rows. With an observer the rows are filled block by block (each
/// block in parallel under `parallel`), so the observer is called between
/// blocks on this thread; each row's arithmetic is unchanged, so the result
/// is bit-identical. Without one, all rows are filled in one pass, as before.
pub(crate) fn symmetric_matrix_observed<F, O: Observe>(
    n: usize,
    distance: F,
    checkpoints: &mut Checkpoints<O>,
) -> Result<Array2<f64>, Halt>
where
    F: Fn(usize, usize) -> f64 + Sync,
{
    checkpoints.enter(Phase::Neighbors, Total::Exact(row_blocks(n)))?;
    let mut matrix = Array2::<f64>::zeros((n, n));
    if n == 0 {
        return Ok(matrix);
    }
    let cells = matrix
        .as_slice_mut()
        .expect("freshly allocated matrix is contiguous");
    if O::ACTIVE {
        in_row_blocks(checkpoints, n, |rows| {
            fill_upper_rows(cells, rows, n, &distance);
        })?;
    } else {
        fill_upper_rows(cells, 0..n, n, &distance);
    }

    for i in 0..n {
        for j in (i + 1)..n {
            matrix[[j, i]] = matrix[[i, j]];
        }
    }
    Ok(matrix)
}

/// Fill the upper triangle of `rows` (row-major, `n` columns) with
/// `distance`, in parallel under `parallel`. Both paths of
/// [`symmetric_matrix_observed`] call this one function, so a block runs the
/// same compiled loop as the single pass (a per-path closure compiled ~12%
/// more instructions for PaCMAP's observed fit).
#[inline(always)]
fn fill_upper_rows<F>(cells: &mut [f64], rows: std::ops::Range<usize>, n: usize, distance: &F)
where
    F: Fn(usize, usize) -> f64 + Sync,
{
    let first = rows.start;
    let block = &mut cells[rows.start * n..rows.end * n];
    let fill = |(k, row): (usize, &mut [f64])| {
        let i = first + k;
        for (j, slot) in row.iter_mut().enumerate().skip(i + 1) {
            *slot = distance(i, j);
        }
    };
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        block.par_chunks_mut(n).enumerate().for_each(fill);
    }
    #[cfg(not(feature = "parallel"))]
    block.chunks_mut(n).enumerate().for_each(fill);
}

/// Total order for `(distance, index)` neighbor candidates: nearer first,
/// ties broken by ascending index. Uses `total_cmp`, so it never panics.
pub(crate) fn nearest_first(a: (f64, usize), b: (f64, usize)) -> Ordering {
    a.0.total_cmp(&b.0).then(a.1.cmp(&b.1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn euclidean_hypot_survives_extreme_coordinates() {
        let a = ndarray::array![3e200, 0.0];
        let b = ndarray::array![0.0, 4e200];
        let d = euclidean_hypot(a.view(), b.view());
        assert!(d.is_finite() && (d / 5e200 - 1.0).abs() < 1e-15);
    }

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

    #[test]
    fn nearest_first_breaks_ties_by_index() {
        let mut v = vec![(1.0, 3), (0.5, 9), (1.0, 1), (0.5, 2)];
        v.sort_by(|&a, &b| nearest_first(a, b));
        assert_eq!(v, vec![(0.5, 2), (0.5, 9), (1.0, 1), (1.0, 3)]);
    }
}
