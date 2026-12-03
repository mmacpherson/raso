use ndarray::{Array1, Array2, ArrayView2};
use thiserror::Error;

/// Errors from fitting or applying principal component analysis.
#[derive(Debug, Error)]
pub enum PcaError {
    #[error("PCA needs at least two samples and one feature")]
    InvalidShape,
    #[error("n_components must be in 1..=min(n_samples, n_features), got {0}")]
    InvalidComponents(usize),
    #[error("input contains a non-finite value")]
    NonFiniteInput,
    #[error("model has not been fitted")]
    NotFitted,
    #[error("input has {got} columns, expected {expected}")]
    DimensionMismatch { expected: usize, got: usize },
    #[error("numerical result is outside the finite f64 range")]
    NumericalOverflow,
    #[error("symmetric eigensolver did not converge")]
    NoConvergence,
}

#[derive(Clone, Debug)]
struct Fitted {
    mean: Array1<f64>,
    components: Array2<f64>,
    variance: Array1<f64>,
    variance_ratio: Array1<f64>,
}

/// Centered, unscaled PCA with an exact symmetric Jacobi eigensolver.
///
/// Component rows are orthonormal feature-space axes. Variances use the sample
/// divisor `n - 1`; ratios use total variance over **all** features, even when
/// only a subset of components is retained. For constant data both are zero.
///
/// This covariance-based solver costs O(n d² + d³) work per bounded sweep count
/// and O(d²) auxiliary storage. Input scaling avoids absolute-tolerance failures
/// for very small/large values. As with other covariance solvers, squaring the
/// singular-value condition number limits accuracy for nearly singular data;
/// use PPCA when a small latent dimension and large feature count make forming
/// the covariance matrix undesirable.
#[derive(Clone, Debug)]
pub struct Pca {
    n_components: usize,
    fitted: Option<Fitted>,
}

impl Default for Pca {
    fn default() -> Self {
        Self::new()
    }
}

impl Pca {
    /// Construct a PCA estimator retaining two components by default.
    pub fn new() -> Self {
        Self {
            n_components: 2,
            fitted: None,
        }
    }

    /// Set retained dimensionality (validated when fitting).
    pub fn n_components(mut self, n: usize) -> Self {
        self.n_components = n;
        self
    }

    /// Fit the mean and orthonormal axes without changing the input.
    pub fn fit(&mut self, data: ArrayView2<'_, f64>) -> Result<&mut Self, PcaError> {
        let (n, d) = data.dim();
        if n < 2 || d == 0 {
            return Err(PcaError::InvalidShape);
        }
        if self.n_components == 0 || self.n_components > n.min(d) {
            return Err(PcaError::InvalidComponents(self.n_components));
        }
        check_finite(data)?;
        // Subtract a per-column origin before averaging: direct division of a
        // large offset can round away a representable small variation. Scaling
        // the differences keeps their sum finite. Opposing extremes can exceed
        // f64 when subtracted; use a scaled absolute mean in that case, then let
        // the explicit centered/variance range checks decide representability.
        let mean = Array1::from_iter(data.columns().into_iter().map(|column| {
            let origin = column[0];
            let difference_scale = column
                .iter()
                .map(|x| (x - origin).abs())
                .fold(0.0_f64, f64::max);
            if difference_scale == 0.0 {
                origin
            } else if difference_scale.is_finite() {
                origin
                    + (column
                        .iter()
                        .map(|x| (x - origin) / difference_scale)
                        .sum::<f64>()
                        / n as f64)
                        * difference_scale
            } else {
                let column_scale = column.iter().fold(0.0_f64, |a, x| a.max(x.abs()));
                (column.iter().map(|x| x / column_scale).sum::<f64>() / n as f64) * column_scale
            }
        }));
        let centered = &data - &mean;
        if centered.iter().any(|x| !x.is_finite()) {
            return Err(PcaError::NumericalOverflow);
        }
        let scale = centered
            .iter()
            .fold(0.0_f64, |a, x| a.max(x.abs()))
            .max(f64::MIN_POSITIVE);
        let centered = centered.mapv(|x| x / scale);
        let covariance = centered.t().dot(&centered) / (n - 1) as f64;
        let total_variance = covariance.diag().sum();
        let (values, vectors) = symmetric_eigen(covariance)?;
        let mut order: Vec<usize> = (0..d).collect();
        order.sort_by(|&i, &j| values[j].total_cmp(&values[i]));
        let k = self.n_components;
        let mut components = Array2::zeros((k, d));
        let mut variance = Array1::zeros(k);
        let mut variance_ratio = Array1::zeros(k);
        for (row, &idx) in order.iter().take(k).enumerate() {
            let eigenvalue = values[idx].max(0.0);
            variance[row] = (eigenvalue * scale) * scale;
            variance_ratio[row] = if total_variance > 0.0 {
                (eigenvalue / total_variance).clamp(0.0, 1.0)
            } else {
                0.0
            };
            components.row_mut(row).assign(&vectors.column(idx));
            // A stable sign convention aids reproducibility; repeated eigenspaces
            // still have no mathematically unique choice of component axes.
            let pivot = (0..d)
                .max_by(|&i, &j| {
                    components[[row, i]]
                        .abs()
                        .total_cmp(&components[[row, j]].abs())
                })
                .unwrap();
            if components[[row, pivot]] < 0.0 {
                components.row_mut(row).mapv_inplace(|x| -x);
            }
        }
        if variance.iter().chain(mean.iter()).any(|x| !x.is_finite()) {
            return Err(PcaError::NumericalOverflow);
        }
        self.fitted = Some(Fitted {
            mean,
            components,
            variance,
            variance_ratio,
        });
        Ok(self)
    }

    /// Fit and return centered component scores for the training samples.
    pub fn fit_transform(&mut self, data: ArrayView2<'_, f64>) -> Result<Array2<f64>, PcaError> {
        self.fit(data)?;
        self.transform(data)
    }

    /// Project new rows using the fitted training mean and axes.
    pub fn transform(&self, data: ArrayView2<'_, f64>) -> Result<Array2<f64>, PcaError> {
        let fitted = self.fitted.as_ref().ok_or(PcaError::NotFitted)?;
        check_columns(data, fitted.mean.len())?;
        check_finite(data)?;
        let centered = &data - &fitted.mean;
        let result = centered.dot(&fitted.components.t());
        check_result(result)
    }

    /// Reconstruct feature-space rows from component scores.
    pub fn inverse_transform(&self, scores: ArrayView2<'_, f64>) -> Result<Array2<f64>, PcaError> {
        let fitted = self.fitted.as_ref().ok_or(PcaError::NotFitted)?;
        check_columns(scores, fitted.components.nrows())?;
        check_finite(scores)?;
        check_result(scores.dot(&fitted.components) + &fitted.mean)
    }

    /// Fitted component axes, as `(n_components, n_features)` rows.
    pub fn components(&self) -> Option<&Array2<f64>> {
        self.fitted.as_ref().map(|s| &s.components)
    }

    /// Training feature means.
    pub fn mean(&self) -> Option<&Array1<f64>> {
        self.fitted.as_ref().map(|s| &s.mean)
    }

    /// Sample variance along each retained axis, in descending order.
    pub fn explained_variance(&self) -> Option<&Array1<f64>> {
        self.fitted.as_ref().map(|s| &s.variance)
    }

    /// Retained variances divided by the full input variance.
    pub fn explained_variance_ratio(&self) -> Option<&Array1<f64>> {
        self.fitted.as_ref().map(|s| &s.variance_ratio)
    }
}

fn check_finite(data: ArrayView2<'_, f64>) -> Result<(), PcaError> {
    if data.iter().any(|x| !x.is_finite()) {
        Err(PcaError::NonFiniteInput)
    } else {
        Ok(())
    }
}

fn check_columns(data: ArrayView2<'_, f64>, expected: usize) -> Result<(), PcaError> {
    if data.ncols() != expected {
        Err(PcaError::DimensionMismatch {
            expected,
            got: data.ncols(),
        })
    } else {
        Ok(())
    }
}

fn check_result(result: Array2<f64>) -> Result<Array2<f64>, PcaError> {
    if result.iter().any(|x| !x.is_finite()) {
        Err(PcaError::NumericalOverflow)
    } else {
        Ok(result)
    }
}

/// Cyclic Jacobi sweeps; stop relative to the covariance scale, not input units.
pub(crate) fn symmetric_eigen(
    mut matrix: Array2<f64>,
) -> Result<(Array1<f64>, Array2<f64>), PcaError> {
    let n = matrix.nrows();
    let mut vectors = Array2::eye(n);
    let norm = matrix.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
    if norm == 0.0 {
        return Ok((Array1::zeros(n), vectors));
    }
    let tolerance = norm * 1e-14;
    for _ in 0..100 {
        let mut largest = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                largest = largest.max(matrix[[p, q]].abs());
            }
        }
        if largest <= tolerance {
            return Ok((matrix.diag().to_owned(), vectors));
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = matrix[[p, q]];
                if apq.abs() <= tolerance {
                    continue;
                }
                let tau = (matrix[[q, q]] - matrix[[p, p]]) / (2.0 * apq);
                let t = if tau >= 0.0 { 1.0 } else { -1.0 } / (tau.abs() + tau.hypot(1.0));
                let c = 1.0 / (1.0 + t * t).sqrt();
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
    }
    Err(PcaError::NoConvergence)
}
