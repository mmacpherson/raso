//! Bounded cyclic Jacobi diagonalization for a finite symmetric matrix.
use super::ManifoldError;
use ndarray::{Array1, Array2};

/// Eigenvalues descending; corresponding eigenvectors are columns.
pub(crate) fn symmetric(
    mut matrix: Array2<f64>,
) -> Result<(Array1<f64>, Array2<f64>), ManifoldError> {
    let n = matrix.nrows();
    let mut vectors = Array2::<f64>::eye(n);
    let scale = matrix.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if scale == 0.0 {
        return Ok((Array1::zeros(n), vectors));
    }
    let tolerance = 4.0 * f64::EPSILON * scale;
    let mut converged = false;
    for _ in 0..100 {
        let mut max_off_diagonal = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let off = matrix[[p, q]];
                max_off_diagonal = max_off_diagonal.max(off.abs());
                if off.abs() <= tolerance {
                    continue;
                }
                let tau = (matrix[[q, q]] - matrix[[p, p]]) / (2.0 * off);
                let tangent = if tau >= 0.0 {
                    1.0 / (tau + tau.hypot(1.0))
                } else {
                    -1.0 / (-tau + tau.hypot(1.0))
                };
                let cosine = 1.0 / tangent.hypot(1.0);
                let sine = tangent * cosine;
                matrix[[p, p]] -= tangent * off;
                matrix[[q, q]] += tangent * off;
                matrix[[p, q]] = 0.0;
                matrix[[q, p]] = 0.0;
                for row in 0..n {
                    if row != p && row != q {
                        let a = matrix[[row, p]];
                        let b = matrix[[row, q]];
                        matrix[[row, p]] = cosine * a - sine * b;
                        matrix[[p, row]] = matrix[[row, p]];
                        matrix[[row, q]] = sine * a + cosine * b;
                        matrix[[q, row]] = matrix[[row, q]];
                    }
                    let a = vectors[[row, p]];
                    let b = vectors[[row, q]];
                    vectors[[row, p]] = cosine * a - sine * b;
                    vectors[[row, q]] = sine * a + cosine * b;
                }
            }
        }
        if max_off_diagonal <= tolerance {
            converged = true;
            break;
        }
    }
    if !converged {
        return Err(ManifoldError::NoConvergence);
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| matrix[[b, b]].total_cmp(&matrix[[a, a]]));
    let values = Array1::from_iter(order.iter().map(|&i| matrix[[i, i]]));
    let sorted_vectors = Array2::from_shape_fn((n, n), |(row, col)| vectors[[row, order[col]]]);
    Ok((values, sorted_vectors))
}
