use crate::Progress;
use crate::linalg::{solver_error, symmetric_eigen_observed};
use crate::progress::{Checkpoints, Observe, Silent, Watch};
use ndarray::{Array1, Array2, ArrayView2};
use std::ops::ControlFlow;
use thiserror::Error;

/// Errors from fitting or applying principal component analysis.
#[derive(Debug, Clone, PartialEq, Error)]
#[non_exhaustive]
pub enum PcaError {
    /// The observer passed to a `fit_with` method asked to stop before the
    /// fit had a usable model.
    #[error("the fit was stopped before it had a usable model")]
    Interrupted,

    /// Input has fewer than two samples or zero features.
    #[error("PCA needs at least two samples and one feature")]
    InvalidShape,
    /// `n_components` is zero or exceeds `min(n_samples, n_features)`.
    #[error("n_components must be in 1..=min(n_samples, n_features), got {0}")]
    InvalidComponents(usize),
    /// Input contains NaN or infinite values.
    #[error("input contains a non-finite value")]
    NonFiniteInput,
    #[error("input has {got} features, expected {expected}")]
    /// Input has the wrong number of columns: features for `transform`,
    /// components for `inverse_transform`.
    FeatureMismatch {
        /// Required number of columns.
        expected: usize,
        /// Number of columns in the input.
        got: usize,
    },
    /// The mean, centered data, variances or output are not finite in `f64`.
    #[error("numerical result is outside the finite f64 range")]
    NumericalOverflow,
    /// The symmetric eigensolver did not converge.
    #[error("symmetric eigensolver did not converge")]
    NoConvergence,
}

/// Centered, unscaled PCA: a symmetric Jacobi eigensolver diagonalizes the
/// covariance matrix (deterministic, not randomized).
///
/// Component rows are orthonormal feature-space axes. Variances use the sample
/// divisor `n - 1`; ratios use total variance over **all** features, even when
/// only a subset of components is retained. For constant data both are zero.
///
/// This covariance-based solver costs O(n d² + d³) work per bounded sweep count
/// and O(d²) auxiliary storage. Input scaling avoids absolute-tolerance failures
/// for very small/large values. Use PPCA when a small latent dimension and large
/// feature count make forming the covariance matrix undesirable.
///
/// # Accuracy
///
/// The solver forms the covariance matrix and diagonalizes it, which
/// squares the condition number of the data. This can introduce eigenvalue
/// errors on the scale of machine precision (2.2e-16) times the largest
/// eigenvalue, with constants that depend on the data and its dimensions.
/// Variances near or below that scale (about 1e-16 of the largest) may lose all
/// relative accuracy, be clamped to zero or be dominated by roundoff, and the
/// axes of such components can be wrong. Variances, and the span of a group of
/// components, are accurate where that group is well separated from the rest of
/// the spectrum. An individual axis is well determined only when its variance
/// is well separated from its neighbours'; nearly tied components, anywhere in
/// the spectrum, have ill-determined axes while their span and variances stay
/// accurate, as with any solver. Transformed coordinates are not at full
/// precision either. Unstandardized features of very different scales and
/// nearly collinear columns are the usual cause. Standardize or rescale the
/// features when their scales differ; use an SVD of the centered data when
/// trailing components matter (scikit-learn's svd_solver="full",
/// numpy.linalg.svd or LAPACK). scikit-learn's default (svd_solver="auto") uses
/// the same kind of covariance solver for dense input with at most 1000
/// features and at least ten times as many rows; its "full" solver is usually
/// more accurate on small singular values, though not always (raso's centering
/// is more accurate under a large common offset). PPCA's closed form uses the
/// same covariance or Gram route.
#[derive(Clone, Debug)]
pub struct Pca {
    n_components: usize,
}

/// A fitted PCA, returned by [`Pca::fit`]: the training mean, the component
/// axes and their variances.
#[derive(Clone, Debug)]
pub struct PcaModel {
    mean: Array1<f64>,
    components: Array2<f64>,
    variance: Array1<f64>,
    variance_ratio: Array1<f64>,
}

impl Default for Pca {
    fn default() -> Self {
        Self::new()
    }
}

impl Pca {
    /// Construct a PCA estimator retaining two components by default.
    pub fn new() -> Self {
        Self { n_components: 2 }
    }

    /// Set retained dimensionality (validated when fitting).
    #[must_use]
    pub fn n_components(mut self, n: usize) -> Self {
        self.n_components = n;
        self
    }

    /// Fit the mean and orthonormal axes without changing the input.
    pub fn fit(&self, data: ArrayView2<'_, f64>) -> Result<PcaModel, PcaError> {
        self.fit_observed(data, &mut Checkpoints::new(Silent))
    }

    /// [`fit`](Self::fit), calling `observer` with [`Progress`] at
    /// each checkpoint: one `Eigensolver` segment per Jacobi sweep, whose units are the sweep's pivot rows.
    ///
    /// If the observer returns `ControlFlow::Break(())`, the fit stops at that
    /// checkpoint and returns [`PcaError::Interrupted`]: this estimator has no
    /// usable partial result. With an observer that always continues, the
    /// result is bit-identical to `fit`.
    ///
    /// [`Progress`]: crate::Progress
    pub fn fit_with<F>(&self, data: ArrayView2<'_, f64>, observer: F) -> Result<PcaModel, PcaError>
    where
        F: FnMut(&Progress) -> ControlFlow<()>,
    {
        self.fit_observed(data, &mut Checkpoints::new(Watch(observer)))
    }

    pub(crate) fn fit_observed<O: Observe>(
        &self,
        data: ArrayView2<'_, f64>,
        checkpoints: &mut Checkpoints<O>,
    ) -> Result<PcaModel, PcaError> {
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
        let (values, vectors) = symmetric_eigen_observed(covariance, checkpoints)
            .map_err(solver_error(PcaError::NoConvergence))?;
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
                .expect("fit validated d >= 1");
            if components[[row, pivot]] < 0.0 {
                components.row_mut(row).mapv_inplace(|x| -x);
            }
        }
        if variance.iter().chain(mean.iter()).any(|x| !x.is_finite()) {
            return Err(PcaError::NumericalOverflow);
        }
        Ok(PcaModel {
            mean,
            components,
            variance,
            variance_ratio,
        })
    }

    /// Fit and return centered component scores for the training samples:
    /// [`fit`](Self::fit) followed by [`PcaModel::transform`] on the same rows.
    pub fn fit_transform(&self, data: ArrayView2<'_, f64>) -> Result<Array2<f64>, PcaError> {
        self.fit(data)?.transform(data)
    }

    /// [`fit_transform`](Self::fit_transform) with an observer, as
    /// [`fit_with`](Self::fit_with).
    pub fn fit_transform_with<F>(
        &self,
        data: ArrayView2<'_, f64>,
        observer: F,
    ) -> Result<Array2<f64>, PcaError>
    where
        F: FnMut(&Progress) -> ControlFlow<()>,
    {
        self.fit_with(data, observer)?.transform(data)
    }
}

impl PcaModel {
    /// Project new rows using the fitted training mean and axes.
    pub fn transform(&self, data: ArrayView2<'_, f64>) -> Result<Array2<f64>, PcaError> {
        check_columns(data, self.mean.len())?;
        check_finite(data)?;
        let centered = &data - &self.mean;
        let result = centered.dot(&self.components.t());
        check_result(result)
    }

    /// Reconstruct feature-space rows from component scores.
    pub fn inverse_transform(&self, scores: ArrayView2<'_, f64>) -> Result<Array2<f64>, PcaError> {
        check_columns(scores, self.components.nrows())?;
        check_finite(scores)?;
        check_result(scores.dot(&self.components) + &self.mean)
    }

    /// Component axes, as `(n_components, n_features)` rows.
    pub fn components(&self) -> &Array2<f64> {
        &self.components
    }

    /// Training feature means.
    pub fn mean(&self) -> &Array1<f64> {
        &self.mean
    }

    /// Sample variance along each retained axis, in descending order.
    pub fn explained_variance(&self) -> &Array1<f64> {
        &self.variance
    }

    /// Retained variances divided by the full input variance.
    pub fn explained_variance_ratio(&self) -> &Array1<f64> {
        &self.variance_ratio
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
        Err(PcaError::FeatureMismatch {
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

impl crate::progress::Interruptible for PcaError {
    fn interrupted() -> Self {
        Self::Interrupted
    }
}
