use ndarray::{Array1, Array2, ArrayView2};
use thiserror::Error;

use crate::linalg::symmetric_eigen;

/// Errors from dense uncentered truncated SVD.
#[derive(Debug, Clone, PartialEq, Error)]
#[non_exhaustive]
pub enum SvdError {
    /// Input has zero samples or zero features.
    #[error("SVD needs at least one sample and one feature")]
    InvalidShape,
    /// `n_components` is zero or exceeds `min(n_samples, n_features)`.
    #[error("n_components must be in 1..=min(n_samples, n_features), got {0}")]
    InvalidComponents(usize),
    /// Input contains NaN or infinite values.
    #[error("input contains a non-finite value")]
    NonFiniteInput,
    /// `transform` or `inverse_transform` was called before a successful fit.
    #[error("model has not been fitted")]
    NotFitted,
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

#[derive(Clone, Debug)]
struct Fitted {
    components: Array2<f64>,
    singular_values: Array1<f64>,
    variance: Array1<f64>,
    variance_ratio: Array1<f64>,
}

/// Dense uncentered SVD for latent semantic analysis.
///
/// Axes are ordered by singular value, not by centered score variance. Reported
/// explained variances use the population divisor `n`, as in scikit-learn's
/// TruncatedSVD. Constant inputs have zero variance ratios. This exact solver
/// forms a scaled `XᵀX` matrix (O(n d² + d³) work, O(d²) auxiliary storage).
/// Squaring the condition number limits accuracy for nearly singular inputs;
/// sparse storage and randomized SVD are not implemented.
#[derive(Clone, Debug)]
pub struct TruncatedSvd {
    n_components: usize,
    fitted: Option<Fitted>,
}

impl Default for TruncatedSvd {
    fn default() -> Self {
        Self::new()
    }
}

impl TruncatedSvd {
    /// Create an unfitted model with two components.
    pub fn new() -> Self {
        Self {
            n_components: 2,
            fitted: None,
        }
    }
    /// Set the number of components, in `1..=min(n_samples, n_features)`
    /// (validated when fitting).
    #[must_use]
    pub fn n_components(mut self, n: usize) -> Self {
        self.n_components = n;
        self
    }

    /// Fit the leading right singular vectors of the uncentered input.
    pub fn fit(&mut self, data: ArrayView2<'_, f64>) -> Result<&mut Self, SvdError> {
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
        let (values, vectors) = symmetric_eigen(normalized.t().dot(&normalized))
            .map_err(|_| SvdError::NoConvergence)?;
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
        self.fitted = Some(Fitted {
            components,
            singular_values,
            variance,
            variance_ratio,
        });
        Ok(self)
    }
    /// Fit and return the training rows projected onto the fitted axes.
    pub fn fit_transform(&mut self, data: ArrayView2<'_, f64>) -> Result<Array2<f64>, SvdError> {
        self.fit(data)?;
        self.transform(data)
    }
    /// Project rows onto the fitted axes without centering.
    pub fn transform(&self, data: ArrayView2<'_, f64>) -> Result<Array2<f64>, SvdError> {
        let fit = self.fitted.as_ref().ok_or(SvdError::NotFitted)?;
        columns(data, fit.components.ncols())?;
        finite(data)?;
        result(data.dot(&fit.components.t()))
    }
    /// Map scores back to feature space as `scores · components`.
    pub fn inverse_transform(&self, data: ArrayView2<'_, f64>) -> Result<Array2<f64>, SvdError> {
        let fit = self.fitted.as_ref().ok_or(SvdError::NotFitted)?;
        columns(data, fit.components.nrows())?;
        finite(data)?;
        result(data.dot(&fit.components))
    }
    /// Right singular vectors as `(n_components, n_features)` rows, each
    /// signed so its largest-magnitude entry is positive. `None` before fitting.
    pub fn components(&self) -> Option<&Array2<f64>> {
        self.fitted.as_ref().map(|x| &x.components)
    }
    /// Singular values of the uncentered input, in descending order. `None` before fitting.
    pub fn singular_values(&self) -> Option<&Array1<f64>> {
        self.fitted.as_ref().map(|x| &x.singular_values)
    }
    /// Variance of the training scores along each axis, with divisor `n`. `None` before fitting.
    pub fn explained_variance(&self) -> Option<&Array1<f64>> {
        self.fitted.as_ref().map(|x| &x.variance)
    }
    /// Explained variances divided by the total variance of all features. `None` before fitting.
    pub fn explained_variance_ratio(&self) -> Option<&Array1<f64>> {
        self.fitted.as_ref().map(|x| &x.variance_ratio)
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
