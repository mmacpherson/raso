//! Dense linear-algebra kernels shared by the projection algorithms.

use ndarray::{Array1, Array2};

use crate::progress::{Checkpoints, Inner, Interruptible, Observe, Phase, Silent, Total, halting};

/// The Jacobi eigensolver hit its sweep limit before the off-diagonal mass
/// fell below tolerance. Callers map this to their own error variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct NoConvergence;

const MAX_SWEEPS: usize = 100;

/// Eigendecomposition of a finite symmetric matrix by cyclic Jacobi rotations.
///
/// Eigenvalues are returned in diagonal order (unsorted); eigenvector `i` is
/// column `i`. Convergence is declared once every off-diagonal entry is at most
/// `4 * EPSILON * max|a_ij|` of the input, so the stopping rule is independent
/// of the matrix's units.
pub(crate) fn symmetric_eigen(
    matrix: Array2<f64>,
) -> Result<(Array1<f64>, Array2<f64>), NoConvergence> {
    silently(symmetric_eigen_observed(
        matrix,
        &mut Checkpoints::new(Silent),
    ))
}

/// A silent computation's result: it cannot have been stopped.
fn silently<T>(result: Result<T, Inner<NoConvergence>>) -> Result<T, NoConvergence> {
    result.map_err(|e| match e {
        Inner::Failed(e) => e,
        Inner::Halt => unreachable!("no observer, no stop"),
    })
}

/// [`symmetric_eigen`], reporting one `Eigensolver` segment per rotating
/// sweep, whose units are the sweep's pivot rows. A stop is `Inner::Halt`,
/// never `NoConvergence`.
pub(crate) fn symmetric_eigen_observed<O: Observe>(
    mut matrix: Array2<f64>,
    checkpoints: &mut Checkpoints<O>,
) -> Result<(Array1<f64>, Array2<f64>), Inner<NoConvergence>> {
    let n = matrix.nrows();
    let mut vectors = Array2::<f64>::eye(n);
    let scale = matrix.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
    if scale == 0.0 {
        return Ok((Array1::zeros(n), vectors));
    }
    let tolerance = 4.0 * f64::EPSILON * scale;
    for _ in 0..MAX_SWEEPS {
        let mut largest = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                largest = largest.max(matrix[[p, q]].abs());
            }
        }
        if largest <= tolerance {
            return Ok((matrix.diag().to_owned(), vectors));
        }
        halting(checkpoints.enter(Phase::Eigensolver, Total::Exact(n)))?;
        for p in 0..n {
            rotate_pivot_row(&mut matrix, &mut vectors, p, tolerance);
            halting(checkpoints.step())?;
        }
    }
    Err(Inner::Failed(NoConvergence))
}

/// [`symmetric_eigen`] with eigenpairs sorted by descending eigenvalue
/// (stable, so equal eigenvalues keep diagonal order).
#[cfg(test)]
pub(crate) fn symmetric_eigen_descending(
    matrix: Array2<f64>,
) -> Result<(Array1<f64>, Array2<f64>), NoConvergence> {
    silently(symmetric_eigen_descending_observed(
        matrix,
        &mut Checkpoints::new(Silent),
    ))
}

/// One pivot row of a Jacobi sweep: rotations (p, q) for every q > p.
/// Not generic, so the silent and observed fits share one compiled kernel.
#[inline(never)]
fn rotate_pivot_row(matrix: &mut Array2<f64>, vectors: &mut Array2<f64>, p: usize, tolerance: f64) {
    let n = matrix.nrows();
    for q in (p + 1)..n {
        let apq = matrix[[p, q]];
        if apq.abs() <= tolerance {
            continue;
        }
        let tau = (matrix[[q, q]] - matrix[[p, p]]) / (2.0 * apq);
        let t = if tau >= 0.0 { 1.0 } else { -1.0 } / (tau.abs() + tau.hypot(1.0));
        let c = 1.0 / t.hypot(1.0);
        let s = t * c;
        matrix[[p, p]] -= t * apq;
        matrix[[q, q]] += t * apq;
        matrix[[p, q]] = 0.0;
        matrix[[q, p]] = 0.0;
        for r in 0..n {
            if r != p && r != q {
                let arp = matrix[[r, p]];
                let arq = matrix[[r, q]];
                matrix[[r, p]] = c * arp - s * arq;
                matrix[[p, r]] = matrix[[r, p]];
                matrix[[r, q]] = s * arp + c * arq;
                matrix[[q, r]] = matrix[[r, q]];
            }
            let vrp = vectors[[r, p]];
            let vrq = vectors[[r, q]];
            vectors[[r, p]] = c * vrp - s * vrq;
            vectors[[r, q]] = s * vrp + c * vrq;
        }
    }
}

/// [`symmetric_eigen_descending`] with progress, as [`symmetric_eigen_observed`].
pub(crate) fn symmetric_eigen_descending_observed<O: Observe>(
    matrix: Array2<f64>,
    checkpoints: &mut Checkpoints<O>,
) -> Result<(Array1<f64>, Array2<f64>), Inner<NoConvergence>> {
    let (values, vectors) = symmetric_eigen_observed(matrix, checkpoints)?;
    let n = values.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
    let sorted_values = Array1::from_iter(order.iter().map(|&i| values[i]));
    let sorted_vectors = Array2::from_shape_fn((n, n), |(row, col)| vectors[[row, order[col]]]);
    Ok((sorted_values, sorted_vectors))
}

/// An observed solve's error as an estimator error: no convergence becomes
/// `no_convergence`, and a stop becomes the estimator's `Interrupted`. For
/// fits that propagate the error straight out, with no recovery in between.
pub(crate) fn solver_error<E: Interruptible>(
    no_convergence: E,
) -> impl FnOnce(Inner<NoConvergence>) -> E {
    move |error| match error {
        Inner::Failed(NoConvergence) => no_convergence,
        Inner::Halt => E::interrupted(),
    }
}

#[cfg(test)]
mod baseline;

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn diagonalizes_and_reconstructs() {
        let a = array![[4.0, 1.0, -2.0], [1.0, 2.0, 0.5], [-2.0, 0.5, 3.0]];
        let (values, vectors) = symmetric_eigen(a.clone()).unwrap();
        let rebuilt = vectors.dot(&Array2::from_diag(&values)).dot(&vectors.t());
        for (x, y) in rebuilt.iter().zip(a.iter()) {
            assert!((x - y).abs() < 1e-12);
        }
        let gram = vectors.t().dot(&vectors);
        for ((i, j), v) in gram.indexed_iter() {
            assert!((v - if i == j { 1.0 } else { 0.0 }).abs() < 1e-12);
        }
    }

    #[test]
    fn zero_matrix_is_trivially_diagonal() {
        let (values, vectors) = symmetric_eigen(Array2::zeros((3, 3))).unwrap();
        assert_eq!(values, Array1::<f64>::zeros(3));
        assert_eq!(vectors, Array2::<f64>::eye(3));
    }

    #[test]
    fn descending_orders_eigenpairs() {
        let a = array![[1.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 2.0]];
        let (values, vectors) = symmetric_eigen_descending(a).unwrap();
        assert_eq!(values, array![3.0, 2.0, 1.0]);
        assert_eq!(vectors.column(0), array![0.0, 1.0, 0.0]);
    }
}
