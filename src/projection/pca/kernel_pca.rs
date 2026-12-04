use crate::linalg::symmetric_eigen;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use thiserror::Error;

/// Positive semidefinite kernels supported by kernel PCA.
#[derive(Clone, Copy, Debug)]
pub enum Kernel {
    /// Gaussian kernel `exp(-gamma * |x - y|²)`; the default, with `gamma = 1`.
    Rbf {
        /// Positive, finite scale on squared distances, in inverse squared
        /// input units: the kernel falls to `1/e` at distance `1/sqrt(gamma)`.
        gamma: f64,
    },
    /// Polynomial kernel `(gamma * <x, y> + coef0)^degree`.
    Polynomial {
        /// Positive, finite scale of the dot product.
        gamma: f64,
        /// Positive exponent, at most `i32::MAX`.
        degree: u32,
        /// Nonnegative, finite constant term.
        coef0: f64,
    },
    /// Normalized dot product; a zero vector has zero similarity to every row.
    Cosine,
}
impl Default for Kernel {
    fn default() -> Self {
        Self::Rbf { gamma: 1. }
    }
}

/// Invalid parameters, invalid input or a numerical failure in kernel PCA.
#[derive(Debug, Clone, PartialEq, Error)]
#[non_exhaustive]
pub enum KernelPcaError {
    /// Input has zero samples or zero features.
    #[error("kernel PCA needs at least one sample and one feature")]
    InvalidShape,
    /// `n_components` is zero or exceeds `n_samples`.
    #[error("n_components must be in 1..=n_samples, got {0}")]
    InvalidComponents(usize),
    /// Kernel parameters are out of range; see [`Kernel`].
    #[error("kernel needs positive finite gamma, positive degree and nonnegative finite coef0")]
    InvalidKernel,
    /// Input contains NaN or infinite values.
    #[error("input contains a non-finite value")]
    NonFiniteInput,
    /// `transform` was called before a successful fit.
    #[error("model has not been fitted")]
    NotFitted,
    #[error("input has {got} features, expected {expected}")]
    /// Input to `transform` has a different feature count from the training data.
    FeatureMismatch {
        /// Feature count of the training data.
        expected: usize,
        /// Feature count of the input.
        got: usize,
    },
    /// A kernel value, eigenvalue, embedding or projection is not finite in `f64`.
    #[error("kernel or projection is outside the finite f64 range")]
    NumericalOverflow,
    /// The symmetric eigensolver did not converge.
    #[error("symmetric eigensolver did not converge")]
    NoConvergence,
    /// The centered Gram matrix has an eigenvalue below
    /// `-max(1e-12 * λ_max, 1e-14 * g_max)`, where `λ_max` is its largest
    /// eigenvalue magnitude and `g_max` its largest entry magnitude.
    #[error("centered kernel has a materially negative eigenvalue")]
    IndefiniteKernel,
}

#[derive(Clone, Debug)]
struct Fitted {
    training: Array2<f64>,
    kernel: Kernel,
    row_mean: Array1<f64>,
    grand_mean: f64,
    eigenvalues: Array1<f64>,
    projection: Array2<f64>,
    embedding: Array2<f64>,
}

/// Exact kernel PCA from a centered dense Gram matrix.
///
/// Uses O(n²) memory and O(n³) bounded Jacobi work. Out-of-sample projection
/// uses the fitted training kernel means (never the query batch mean).
/// Requested numerically zero modes are retained as zero columns. An inverse
/// feature mapping is not defined; no approximate inverse is fitted.
#[derive(Clone, Debug)]
pub struct KernelPca {
    n_components: usize,
    kernel: Kernel,
    fitted: Option<Fitted>,
}
impl Default for KernelPca {
    fn default() -> Self {
        Self::new()
    }
}
impl KernelPca {
    /// Create an unfitted model with two components and the default
    /// [`Kernel::Rbf`] with `gamma = 1`.
    pub fn new() -> Self {
        Self {
            n_components: 2,
            kernel: Kernel::default(),
            fitted: None,
        }
    }
    /// Set the number of components, in `1..=n_samples` (validated when
    /// fitting).
    #[must_use]
    pub fn n_components(mut self, n: usize) -> Self {
        self.n_components = n;
        self
    }
    /// Set the kernel (default [`Kernel::Rbf`] with `gamma = 1`).
    #[must_use]
    pub fn kernel(mut self, kernel: Kernel) -> Self {
        self.kernel = kernel;
        self
    }
    /// Fit by eigendecomposition of the centered training Gram matrix. The
    /// training rows are stored for `transform`. A failed fit keeps the
    /// previous fitted state.
    pub fn fit(&mut self, data: ArrayView2<'_, f64>) -> Result<&mut Self, KernelPcaError> {
        let (n, d) = data.dim();
        if n == 0 || d == 0 {
            return Err(KernelPcaError::InvalidShape);
        }
        if self.n_components == 0 || self.n_components > n {
            return Err(KernelPcaError::InvalidComponents(self.n_components));
        }
        finite(data)?;
        valid_kernel(self.kernel)?;
        let mut gram = Array2::zeros((n, n));
        for i in 0..n {
            for j in i..n {
                let v = kernel_value(self.kernel, data.row(i), data.row(j))?;
                gram[[i, j]] = v;
                gram[[j, i]] = v;
            }
        }
        let row_mean = Array1::from_iter(gram.rows().into_iter().map(stable_mean));
        let grand_mean = stable_mean(row_mean.view());
        for i in 0..n {
            for j in 0..n {
                gram[[i, j]] = gram[[i, j]] - row_mean[i] - row_mean[j] + grand_mean;
            }
        }
        finite_result(&gram)?;
        let scale = gram.iter().fold(0_f64, |a, v| a.max(v.abs()));
        let scale = if scale == 0. { 1. } else { scale };
        let (values, vectors) =
            symmetric_eigen(gram / scale).map_err(|_| KernelPcaError::NoConvergence)?;
        let largest = values.iter().fold(0_f64, |a, v| a.max(v.abs()));
        let tolerance = largest * 1e-12;
        if values.iter().any(|&v| v < -tolerance.max(1e-14)) {
            return Err(KernelPcaError::IndefiniteKernel);
        }
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
        let k = self.n_components;
        let mut eigenvalues = Array1::zeros(k);
        let mut embedding = Array2::zeros((n, k));
        let mut projection = Array2::zeros((n, k));
        for (col, &idx) in order.iter().take(k).enumerate() {
            let value = if values[idx] > tolerance {
                values[idx] * scale
            } else {
                0.
            };
            eigenvalues[col] = value;
            if value > 0. {
                let norm = value.sqrt();
                let pivot = (0..n)
                    .max_by(|&a, &b| vectors[[a, idx]].abs().total_cmp(&vectors[[b, idx]].abs()))
                    .expect("fit validated n >= 1");
                let sign = if vectors[[pivot, idx]] < 0. { -1. } else { 1. };
                for i in 0..n {
                    embedding[[i, col]] = sign * vectors[[i, idx]] * norm;
                    projection[[i, col]] = sign * vectors[[i, idx]] / norm;
                }
            }
        }
        if eigenvalues.iter().any(|v| !v.is_finite()) {
            return Err(KernelPcaError::NumericalOverflow);
        }
        finite_result(&embedding)?;
        finite_result(&projection)?;
        self.fitted = Some(Fitted {
            training: data.to_owned(),
            kernel: self.kernel,
            row_mean,
            grand_mean,
            eigenvalues,
            projection,
            embedding,
        });
        Ok(self)
    }
    /// Fit and return the training embedding.
    pub fn fit_transform(
        &mut self,
        data: ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, KernelPcaError> {
        self.fit(data)?;
        Ok(self
            .fitted
            .as_ref()
            .expect("fit populated the model")
            .embedding
            .clone())
    }
    /// Project new rows by centering their kernel against the training rows
    /// with the fitted training means.
    pub fn transform(&self, data: ArrayView2<'_, f64>) -> Result<Array2<f64>, KernelPcaError> {
        let fit = self.fitted.as_ref().ok_or(KernelPcaError::NotFitted)?;
        if data.ncols() != fit.training.ncols() {
            return Err(KernelPcaError::FeatureMismatch {
                expected: fit.training.ncols(),
                got: data.ncols(),
            });
        }
        finite(data)?;
        let n = fit.training.nrows();
        let mut gram = Array2::zeros((data.nrows(), n));
        for i in 0..data.nrows() {
            for j in 0..n {
                gram[[i, j]] = kernel_value(fit.kernel, data.row(i), fit.training.row(j))?;
            }
            let mean = stable_mean(gram.row(i));
            for j in 0..n {
                gram[[i, j]] = gram[[i, j]] - mean - fit.row_mean[j] + fit.grand_mean;
            }
        }
        let result = gram.dot(&fit.projection);
        finite_result(&result)?;
        Ok(result)
    }
    /// Retained eigenvalues of the centered Gram matrix, in descending order;
    /// numerically zero modes are reported as 0. `None` before fitting.
    pub fn eigenvalues(&self) -> Option<&Array1<f64>> {
        self.fitted.as_ref().map(|f| &f.eigenvalues)
    }
    /// Training embedding, shape `(n_samples, n_components)`: eigenvectors
    /// scaled by the square roots of their eigenvalues. `None` before fitting.
    pub fn embedding(&self) -> Option<&Array2<f64>> {
        self.fitted.as_ref().map(|f| &f.embedding)
    }
}
fn valid_kernel(k: Kernel) -> Result<(), KernelPcaError> {
    let valid = match k {
        Kernel::Rbf { gamma } => gamma.is_finite() && gamma > 0.,
        Kernel::Polynomial {
            gamma,
            degree,
            coef0,
        } => {
            gamma.is_finite()
                && gamma > 0.
                && degree > 0
                && degree <= i32::MAX as u32
                && coef0.is_finite()
                && coef0 >= 0.
        }
        Kernel::Cosine => true,
    };
    if valid {
        Ok(())
    } else {
        Err(KernelPcaError::InvalidKernel)
    }
}
fn kernel_value(
    k: Kernel,
    a: ArrayView1<'_, f64>,
    b: ArrayView1<'_, f64>,
) -> Result<f64, KernelPcaError> {
    let v = match k {
        Kernel::Rbf { gamma } => {
            let root = gamma.sqrt();
            let distance = a.iter().zip(b).fold(0_f64, |norm, (&a, &b)| {
                let delta = a - b;
                let weighted = if delta.is_finite() {
                    delta * root
                } else {
                    a * root - b * root
                };
                norm.hypot(weighted)
            });
            // Subtract the common all-ones kernel before centering. This
            // changes no centered feature geometry and avoids cancellation
            // when every RBF entry is close to one.
            (-distance * distance).exp_m1()
        }
        Kernel::Polynomial {
            gamma,
            degree,
            coef0,
        } => {
            let dot = a.iter().zip(b).map(|(&a, &b)| a * b).sum::<f64>();
            let z = gamma * dot;
            let degree_i32 = i32::try_from(degree).expect("validated degree <= i32::MAX");
            let constant = coef0.powi(degree_i32);
            // Remove the common constant kernel before centering. log1p /
            // expm1 retain the variable term when z is tiny relative to coef0.
            let log_ratio = f64::from(degree) * (z / coef0).ln_1p();
            if coef0 > 0.0 && constant > 0.0 && log_ratio.abs() < 0.5 {
                constant * log_ratio.exp_m1()
            } else {
                (z + coef0).powi(degree_i32) - constant
            }
        }
        Kernel::Cosine => {
            let sa = a.iter().fold(0_f64, |m, v| m.max(v.abs()));
            let sb = b.iter().fold(0_f64, |m, v| m.max(v.abs()));
            // Subtract one from every kernel entry before centering. For
            // nonzero vectors, cosine(a,b)-1 = -||unit(a)-unit(b)||²/2,
            // preserving tiny angular differences without dot-product
            // cancellation. A zero vector's actual cosine is zero, so its
            // shifted similarity is -1 (including zero against zero).
            if sa == 0. || sb == 0. {
                -1.
            } else {
                let na = a.iter().fold(0_f64, |norm, &x| norm.hypot(x / sa));
                let nb = b.iter().fold(0_f64, |norm, &x| norm.hypot(x / sb));
                -0.5 * a
                    .iter()
                    .zip(b)
                    .map(|(&x, &y)| {
                        let difference = (x / sa) / na - (y / sb) / nb;
                        difference * difference
                    })
                    .sum::<f64>()
            }
        }
    };
    if v.is_finite() {
        Ok(v)
    } else {
        Err(KernelPcaError::NumericalOverflow)
    }
}
fn finite(data: ArrayView2<'_, f64>) -> Result<(), KernelPcaError> {
    if data.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(KernelPcaError::NonFiniteInput)
    }
}
fn finite_result(data: &Array2<f64>) -> Result<(), KernelPcaError> {
    if data.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(KernelPcaError::NumericalOverflow)
    }
}

// An origin-relative mean keeps exactly constant kernels exactly constant.
fn stable_mean(row: ArrayView1<'_, f64>) -> f64 {
    let origin = row[0];
    let value = origin
        + row
            .iter()
            .map(|x| (x - origin) / row.len() as f64)
            .sum::<f64>();
    if value.is_finite() {
        value
    } else {
        row.iter().map(|x| x / row.len() as f64).sum()
    }
}
