use crate::Progress;
use crate::progress::{Checkpoints, Observe, Silent, Watch};
use ndarray::{Array1, Array2, ArrayView2};
use std::ops::ControlFlow;
use thiserror::Error;

use crate::linalg::{solver_error, symmetric_eigen_observed};

/// Errors from dense uncentered truncated SVD.
#[derive(Debug, Clone, PartialEq, Error)]
#[non_exhaustive]
pub enum SvdError {
    /// The observer passed to a `fit_with` method asked to stop before the
    /// fit had a usable model.
    #[error("the fit was stopped before it had a usable model")]
    Interrupted,

    /// Input has zero samples or zero features.
    #[error("SVD needs at least one sample and one feature")]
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
    /// The input shifted by its first row (used only to compute explained
    /// variance; the axes are uncentered), singular values, explained variances
    /// or transformed output are not finite in `f64`.
    #[error("numerical result is outside the finite f64 range")]
    NumericalOverflow,
    /// The symmetric eigensolver did not converge.
    #[error("symmetric eigensolver did not converge")]
    NoConvergence,
}

/// Dense uncentered SVD for latent semantic analysis.
///
/// Axes are ordered by singular value, not by centered score variance. Reported
/// explained variances use the population divisor `n`, as in scikit-learn's
/// TruncatedSVD. Constant inputs have zero variance ratios. This deterministic
/// solver forms a scaled `XᵀX` matrix (O(n d² + d³) work, O(d²) auxiliary
/// storage) and diagonalizes it; sparse storage and randomized SVD are not
/// implemented.
///
/// # Accuracy
///
/// The solver forms the Gram matrix XᵀX of the uncentered data and
/// diagonalizes it, which squares the condition number: its eigenvalues are the
/// squared singular values. This can introduce errors on the scale of machine
/// precision (2.2e-16) times the largest eigenvalue, with constants that depend
/// on the data and its dimensions, so singular values below about 1e-8 of the
/// largest may lose all relative accuracy, be clamped to zero or be dominated
/// by roundoff, and their axes can be wrong. Variances, and the span of a group
/// of components, are accurate where that group is well separated from the rest
/// of the spectrum. An individual axis is well determined only when its
/// variance is well separated from its neighbours'; nearly tied components,
/// anywhere in the spectrum, have ill-determined axes while their span and
/// variances stay accurate, as with any solver. Transformed coordinates are not
/// at full precision either. explained_variance is not a Gram eigenvalue: it is
/// the centered variance of the scores on the fitted axes, recomputed after the
/// fit. It need not be in descending order and it is affected through
/// inaccurate axes; with a large nonzero mean the largest singular value is
/// much larger than any centered variance. Center the data or use PCA when a
/// large mean is the cause, standardize or rescale the features when their
/// scales differ, and use an SVD of the data matrix when trailing components
/// matter (numpy.linalg.svd or LAPACK). PPCA's closed form uses the same
/// covariance or Gram route.
#[derive(Clone, Debug)]
pub struct TruncatedSvd {
    n_components: usize,
}

/// A fitted truncated SVD, returned by [`TruncatedSvd::fit`]: the axes,
/// singular values and explained variances.
#[derive(Clone, Debug)]
pub struct TruncatedSvdModel {
    components: Array2<f64>,
    singular_values: Array1<f64>,
    variance: Array1<f64>,
    variance_ratio: Array1<f64>,
}

impl Default for TruncatedSvd {
    fn default() -> Self {
        Self::new()
    }
}

impl TruncatedSvd {
    /// Create a truncated SVD with two components.
    pub fn new() -> Self {
        Self { n_components: 2 }
    }
    /// Set the number of components, in `1..=min(n_samples, n_features)`
    /// (validated when fitting).
    #[must_use]
    pub fn n_components(mut self, n: usize) -> Self {
        self.n_components = n;
        self
    }

    /// Fit the leading right singular vectors of the uncentered input.
    pub fn fit(&self, data: ArrayView2<'_, f64>) -> Result<TruncatedSvdModel, SvdError> {
        self.fit_observed(data, &mut Checkpoints::new(Silent))
    }

    /// [`fit`](Self::fit), calling `observer` with [`Progress`] at
    /// each checkpoint: one `Eigensolver` segment per Jacobi sweep, whose units are the sweep's pivot rows.
    ///
    /// If the observer returns `ControlFlow::Break(())`, the fit stops at that
    /// checkpoint and returns [`SvdError::Interrupted`]: this estimator has no
    /// usable partial result. With an observer that always continues, the
    /// result is bit-identical to `fit`.
    ///
    /// [`Progress`]: crate::Progress
    pub fn fit_with<F>(
        &self,
        data: ArrayView2<'_, f64>,
        observer: F,
    ) -> Result<TruncatedSvdModel, SvdError>
    where
        F: FnMut(&Progress) -> ControlFlow<()>,
    {
        self.fit_observed(data, &mut Checkpoints::new(Watch(observer)))
    }

    pub(crate) fn fit_observed<O: Observe>(
        &self,
        data: ArrayView2<'_, f64>,
        checkpoints: &mut Checkpoints<O>,
    ) -> Result<TruncatedSvdModel, SvdError> {
        let (n, d) = data.dim();
        if n == 0 || d == 0 {
            return Err(SvdError::InvalidShape);
        }
        if self.n_components == 0 || self.n_components > n.min(d) {
            return Err(SvdError::InvalidComponents(self.n_components));
        }
        finite(data)?;
        let scale = data.iter().fold(0_f64, |a, x| a.max(x.abs()));
        let scale = if scale == 0. { 1. } else { scale };
        let normalized = data.mapv(|x| x / scale);
        let (values, vectors) =
            symmetric_eigen_observed(normalized.t().dot(&normalized), checkpoints)
                .map_err(solver_error(SvdError::NoConvergence))?;
        let mut order: Vec<usize> = (0..d).collect();
        order.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
        let k = self.n_components;
        let mut components = Array2::zeros((k, d));
        let mut singular_values = Array1::zeros(k);
        for (row, &idx) in order.iter().take(k).enumerate() {
            components.row_mut(row).assign(&vectors.column(idx));
            let pivot = (0..d)
                .max_by(|&a, &b| {
                    components[[row, a]]
                        .abs()
                        .total_cmp(&components[[row, b]].abs())
                })
                .expect("fit validated d >= 1");
            if components[[row, pivot]] < 0. {
                components.row_mut(row).mapv_inplace(|x| -x);
            }
            singular_values[row] = values[idx].max(0.).sqrt() * scale;
        }
        // Center only for variance reporting, before scaling: this preserves
        // representable variation atop large offsets. The fitted axes and
        // transform remain strictly uncentered.
        let mut centered = data.to_owned();
        for j in 0..d {
            let origin = data[[0, j]];
            centered.column_mut(j).mapv_inplace(|x| x - origin);
        }
        if centered.iter().any(|x| !x.is_finite()) {
            return Err(SvdError::NumericalOverflow);
        }
        let variance_scale = centered.iter().fold(0_f64, |a, x| a.max(x.abs()));
        let variance_scale = if variance_scale == 0. {
            1.
        } else {
            variance_scale
        };
        centered.mapv_inplace(|x| x / variance_scale);
        let scores = centered.dot(&components.t());
        let total = column_variances(centered.view()).sum();
        let scaled_variance = column_variances(scores.view());
        let variance = scaled_variance.mapv(|v| (v * variance_scale) * variance_scale);
        let variance_ratio = scaled_variance.mapv(|v| {
            if total > 0. {
                (v / total).clamp(0., 1.)
            } else {
                0.
            }
        });
        if singular_values
            .iter()
            .chain(variance.iter())
            .chain(variance_ratio.iter())
            .any(|x| !x.is_finite())
        {
            return Err(SvdError::NumericalOverflow);
        }
        Ok(TruncatedSvdModel {
            components,
            singular_values,
            variance,
            variance_ratio,
        })
    }
    /// Fit and return the training rows projected onto the fitted axes:
    /// [`fit`](Self::fit) followed by [`TruncatedSvdModel::transform`] on the
    /// same rows.
    pub fn fit_transform(&self, data: ArrayView2<'_, f64>) -> Result<Array2<f64>, SvdError> {
        self.fit(data)?.transform(data)
    }

    /// [`fit_transform`](Self::fit_transform) with an observer, as
    /// [`fit_with`](Self::fit_with).
    pub fn fit_transform_with<F>(
        &self,
        data: ArrayView2<'_, f64>,
        observer: F,
    ) -> Result<Array2<f64>, SvdError>
    where
        F: FnMut(&Progress) -> ControlFlow<()>,
    {
        self.fit_with(data, observer)?.transform(data)
    }
}

impl TruncatedSvdModel {
    /// Project rows onto the fitted axes without centering.
    pub fn transform(&self, data: ArrayView2<'_, f64>) -> Result<Array2<f64>, SvdError> {
        columns(data, self.components.ncols())?;
        finite(data)?;
        result(data.dot(&self.components.t()))
    }
    /// Map scores back to feature space as `scores · components`.
    pub fn inverse_transform(&self, data: ArrayView2<'_, f64>) -> Result<Array2<f64>, SvdError> {
        columns(data, self.components.nrows())?;
        finite(data)?;
        result(data.dot(&self.components))
    }
    /// Right singular vectors as `(n_components, n_features)` rows, each
    /// signed so its largest-magnitude entry is positive.
    pub fn components(&self) -> &Array2<f64> {
        &self.components
    }
    /// Singular values of the uncentered input, in descending order.
    pub fn singular_values(&self) -> &Array1<f64> {
        &self.singular_values
    }
    /// Variance of the training scores along each axis, with divisor `n`.
    pub fn explained_variance(&self) -> &Array1<f64> {
        &self.variance
    }
    /// Explained variances divided by the total variance of all features.
    pub fn explained_variance_ratio(&self) -> &Array1<f64> {
        &self.variance_ratio
    }
}

fn column_variances(data: ArrayView2<'_, f64>) -> Array1<f64> {
    Array1::from_iter(data.columns().into_iter().map(|c| {
        let origin = c[0];
        let mean = c.iter().map(|x| x - origin).sum::<f64>() / c.len() as f64;
        c.iter().map(|x| ((x - origin) - mean).powi(2)).sum::<f64>() / c.len() as f64
    }))
}
fn finite(data: ArrayView2<'_, f64>) -> Result<(), SvdError> {
    if data.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(SvdError::NonFiniteInput)
    }
}
fn columns(data: ArrayView2<'_, f64>, expected: usize) -> Result<(), SvdError> {
    if data.ncols() == expected {
        Ok(())
    } else {
        Err(SvdError::FeatureMismatch {
            expected,
            got: data.ncols(),
        })
    }
}
fn result(data: Array2<f64>) -> Result<Array2<f64>, SvdError> {
    if data.iter().all(|x| x.is_finite()) {
        Ok(data)
    } else {
        Err(SvdError::NumericalOverflow)
    }
}

impl crate::progress::Interruptible for SvdError {
    fn interrupted() -> Self {
        Self::Interrupted
    }
}
