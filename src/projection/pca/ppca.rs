//! Probabilistic PCA via Tipping–Bishop expectation maximization.

use ndarray::{Array1, Array2, ArrayView2};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use thiserror::Error;

/// Invalid inputs or numerical failure in probabilistic PCA.
#[derive(Debug, Clone, PartialEq, Error)]
#[non_exhaustive]
pub enum PpcaError {
    #[error("PPCA requires at least two samples and one feature")]
    InvalidShape,
    #[error("n_components must be positive, less than n_features, and less than n_samples")]
    InvalidComponents,
    #[error("max_iter must be positive and tol must be finite and positive")]
    InvalidOptimization,
    #[error("input contains a non-finite value")]
    NonFiniteInput,
    #[error("model has not been fit")]
    NotFit,
    #[error("input has {got} columns, expected {expected}")]
    DimensionMismatch { expected: usize, got: usize },
    #[error("PPCA exceeded the representable numerical range")]
    NumericalFailure,
}

struct FittedState {
    mean: Array1<f64>,
    components: Array2<f64>,
    posterior: Array2<f64>,
    scale: f64,
    noise_variance: f64,
    history: Vec<f64>,
}

/// Probabilistic PCA with an isotropic Gaussian observation-noise model.
///
/// EM uses only data-by-latent and latent-by-latent matrices: no feature
/// covariance matrix is materialized. An iteration costs
/// `O(n*d*k + (n+d)*k*k + k*k*k)` and stores `O(n*d + (n+d)*k + k*k)` values.
/// Initialization is reproducible and does not require operating-system entropy.
///
/// `components()` contains loading vectors as rows, not orthonormal PCA axes.
/// `transform()` returns posterior latent means; `inverse_transform()` returns
/// their generative reconstruction (which includes posterior shrinkage).
///
/// To keep constant/rank-deficient data well-defined, noise variance has a
/// floor of `1e-10 * max_abs_centered_input^2` (or `1e-10` for constant data).
/// The iteration limit returns the last accepted model, even if the tolerance
/// has not yet been reached; inspect the likelihood history for convergence.
///
/// Reference: Tipping & Bishop (1999), Appendix B, equations 25–28.
pub struct Ppca {
    n_components: usize,
    max_iter: usize,
    tol: f64,
    seed: u64,
    state: Option<FittedState>,
}

impl Default for Ppca {
    fn default() -> Self {
        Self::new()
    }
}

impl Ppca {
    pub fn new() -> Self {
        Self {
            n_components: 2,
            max_iter: 500,
            tol: 1e-6,
            seed: 0,
            state: None,
        }
    }

    pub fn n_components(mut self, value: usize) -> Self {
        self.n_components = value;
        self
    }

    pub fn max_iter(mut self, value: usize) -> Self {
        self.max_iter = value;
        self
    }

    /// Relative tolerance on successive log likelihoods of scale-normalized data.
    ///
    /// Normalization makes the stopping criterion independent of input units;
    /// the stored history is converted back to original-data log likelihoods.
    pub fn tol(mut self, value: f64) -> Self {
        self.tol = value;
        self
    }

    pub fn random_state(mut self, value: u64) -> Self {
        self.seed = value;
        self
    }

    pub fn mean(&self) -> Option<&Array1<f64>> {
        self.state.as_ref().map(|s| &s.mean)
    }

    /// Loading vectors as `(n_components, n_features)` rows.
    pub fn components(&self) -> Option<&Array2<f64>> {
        self.state.as_ref().map(|s| &s.components)
    }

    pub fn noise_variance(&self) -> Option<f64> {
        self.state.as_ref().map(|s| s.noise_variance)
    }

    /// Total log likelihood, including initialization and accepted EM updates.
    pub fn log_likelihood_history(&self) -> Option<&[f64]> {
        self.state.as_ref().map(|s| s.history.as_slice())
    }

    pub fn fit_transform(&mut self, data: ArrayView2<'_, f64>) -> Result<Array2<f64>, PpcaError> {
        self.fit(data)?;
        self.transform(data)
    }

    pub fn fit(&mut self, data: ArrayView2<'_, f64>) -> Result<&mut Self, PpcaError> {
        let (n, d) = data.dim();
        let k = self.n_components;
        if n < 2 || d == 0 {
            return Err(PpcaError::InvalidShape);
        }
        if k == 0 || k >= d || k >= n {
            return Err(PpcaError::InvalidComponents);
        }
        if self.max_iter == 0 || !self.tol.is_finite() || self.tol <= 0.0 {
            return Err(PpcaError::InvalidOptimization);
        }
        check_finite(data)?;
        let (mean, centered, scale) = center_scaled(data)?;
        let total: f64 = centered.iter().map(|v| v * v).sum();
        let floor = 1e-10;
        let mut noise = (total / (n * d) as f64 * 0.5).max(floor);
        let init_scale = (total / (n * d * k) as f64).sqrt();
        let mut rng = ChaCha8Rng::seed_from_u64(self.seed);
        let mut w = Array2::from_shape_fn((d, k), |_| (rng.random::<f64>() - 0.5) * init_scale);
        let jacobian = n as f64 * d as f64 * scale.ln();
        let mut current = likelihood(&centered, &w, noise)?;
        let mut history = vec![current - jacobian];
        for _ in 0..self.max_iter {
            let (inv_m, _) = inverse_spd(&latent_covariance(&w, noise))?;
            let z = centered.dot(&w).dot(&inv_m);
            let mut second = z.t().dot(&z);
            second.scaled_add(n as f64 * noise, &inv_m);
            let (inverse_second, _) = inverse_spd(&second)?;
            let next_w = centered.t().dot(&z).dot(&inverse_second);

            // Eq. 28 written as residual SSE plus posterior covariance trace.
            // This avoids subtracting two almost equal large squared norms.
            let residual = &centered - &z.dot(&next_w.t());
            let residual_ss: f64 = residual.iter().map(|v| v * v).sum();
            let gram = next_w.t().dot(&next_w);
            let uncertainty = (&gram * &inv_m).sum() * n as f64 * noise;
            let next_noise = ((residual_ss + uncertainty) / (n * d) as f64).max(floor);
            let next = likelihood(&centered, &next_w, next_noise)?;
            // An EM update cannot lower the objective. Near numerical limits,
            // retain the last accepted model rather than expose a regression.
            if next < current {
                if history.len() == 1 {
                    history.push(current - jacobian);
                }
                break;
            }
            let delta = next - current;
            w = next_w;
            noise = next_noise;
            history.push(next - jacobian);
            let converged = delta <= self.tol * (1.0 + current.abs());
            current = next;
            if converged {
                break;
            }
        }
        let (inv_m, _) = inverse_spd(&latent_covariance(&w, noise))?;
        let posterior = inv_m.dot(&w.t());
        let components = w.t().mapv(|v| v * scale);
        let noise_std = noise.sqrt() * scale;
        let noise_variance = noise_std * noise_std;
        if !noise_variance.is_finite()
            || noise_variance <= 0.0
            || !components.iter().all(|v| v.is_finite())
            || !history.iter().all(|v| v.is_finite())
        {
            return Err(PpcaError::NumericalFailure);
        }
        self.state = Some(FittedState {
            mean,
            components,
            posterior,
            scale,
            noise_variance,
            history,
        });
        Ok(self)
    }

    pub fn transform(&self, data: ArrayView2<'_, f64>) -> Result<Array2<f64>, PpcaError> {
        let state = self.state.as_ref().ok_or(PpcaError::NotFit)?;
        check_columns(data, state.mean.len())?;
        let centered = Array2::from_shape_fn(data.dim(), |(i, j)| {
            (data[[i, j]] - state.mean[j]) / state.scale
        });
        checked_output(centered.dot(&state.posterior.t()))
    }

    pub fn inverse_transform(&self, data: ArrayView2<'_, f64>) -> Result<Array2<f64>, PpcaError> {
        let state = self.state.as_ref().ok_or(PpcaError::NotFit)?;
        check_columns(data, state.components.nrows())?;
        let mut result = data.dot(&state.components);
        for mut row in result.rows_mut() {
            row += &state.mean;
        }
        checked_output(result)
    }
}

fn check_columns(data: ArrayView2<'_, f64>, expected: usize) -> Result<(), PpcaError> {
    if data.ncols() != expected {
        return Err(PpcaError::DimensionMismatch {
            expected,
            got: data.ncols(),
        });
    }
    check_finite(data)
}

fn check_finite(data: ArrayView2<'_, f64>) -> Result<(), PpcaError> {
    if data.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(PpcaError::NonFiniteInput)
    }
}

fn checked_output(data: Array2<f64>) -> Result<Array2<f64>, PpcaError> {
    if data.iter().all(|v| v.is_finite()) {
        Ok(data)
    } else {
        Err(PpcaError::NumericalFailure)
    }
}

fn center_scaled(data: ArrayView2<'_, f64>) -> Result<(Array1<f64>, Array2<f64>, f64), PpcaError> {
    let (n, d) = data.dim();
    // Accumulate offsets from a real observation so large common offsets
    // do not erase small, representable variation before centering. Scaling
    // the offsets bounds their sum. If a finite pair's difference overflows,
    // fall back to scaling the original values (that column spans both signs).
    let mean = Array1::from_iter(data.columns().into_iter().map(|column| {
        let origin = column[0];
        let offset_scale = column
            .iter()
            .map(|x| (x - origin).abs())
            .fold(0.0_f64, f64::max);
        if offset_scale == 0.0 {
            origin
        } else if offset_scale.is_finite() {
            let normalized_sum =
                compensated_sum(column.iter().map(|x| (x - origin) / offset_scale));
            origin + (normalized_sum / n as f64) * offset_scale
        } else {
            let column_scale = column.iter().fold(0.0_f64, |a, x| a.max(x.abs()));
            (compensated_sum(column.iter().map(|x| x / column_scale)) / n as f64) * column_scale
        }
    }));
    let mut centered = Array2::from_shape_fn((n, d), |(i, j)| data[[i, j]] - mean[j]);
    let scale = centered.iter().map(|v| v.abs()).fold(0.0, f64::max);
    if !scale.is_finite() || !mean.iter().all(|v: &f64| v.is_finite()) {
        return Err(PpcaError::NumericalFailure);
    }
    let scale = if scale == 0.0 { 1.0 } else { scale };
    centered.mapv_inplace(|v| v / scale);
    Ok((mean, centered, scale))
}

fn compensated_sum(values: impl Iterator<Item = f64>) -> f64 {
    let mut sum = 0.0;
    let mut correction = 0.0;
    for value in values {
        let adjusted = value - correction;
        let next = sum + adjusted;
        correction = (next - sum) - adjusted;
        sum = next;
    }
    sum
}

fn latent_covariance(w: &Array2<f64>, noise: f64) -> Array2<f64> {
    let mut matrix = w.t().dot(w);
    for i in 0..matrix.nrows() {
        matrix[[i, i]] += noise;
    }
    matrix
}

/// Cholesky inverse and log determinant, only for latent-sized matrices.
fn inverse_spd(matrix: &Array2<f64>) -> Result<(Array2<f64>, f64), PpcaError> {
    let k = matrix.nrows();
    let mut lower = Array2::<f64>::zeros((k, k));
    for i in 0..k {
        for j in 0..=i {
            let mut value = matrix[[i, j]];
            for p in 0..j {
                value -= lower[[i, p]] * lower[[j, p]];
            }
            if i == j {
                if !value.is_finite() || value <= 0.0 {
                    return Err(PpcaError::NumericalFailure);
                }
                lower[[i, j]] = value.sqrt();
            } else {
                lower[[i, j]] = value / lower[[j, j]];
            }
        }
    }
    let logdet = 2.0 * (0..k).map(|i| lower[[i, i]].ln()).sum::<f64>();
    let mut inverse = Array2::<f64>::zeros((k, k));
    for col in 0..k {
        let mut y = vec![0.0; k];
        for i in 0..k {
            let mut value = if i == col { 1.0 } else { 0.0 };
            for j in 0..i {
                value -= lower[[i, j]] * y[j];
            }
            y[i] = value / lower[[i, i]];
        }
        for i in (0..k).rev() {
            let mut value = y[i];
            for j in (i + 1)..k {
                value -= lower[[j, i]] * inverse[[j, col]];
            }
            inverse[[i, col]] = value / lower[[i, i]];
        }
    }
    Ok((inverse, logdet))
}

fn likelihood(data: &Array2<f64>, w: &Array2<f64>, noise: f64) -> Result<f64, PpcaError> {
    let (n, d) = data.dim();
    let k = w.ncols();
    let (inverse, logdet_m) = inverse_spd(&latent_covariance(w, noise))?;
    let z = data.dot(w).dot(&inverse);
    let residual = data - &z.dot(&w.t());
    let quadratic =
        residual.iter().map(|v| v * v).sum::<f64>() / noise + z.iter().map(|v| v * v).sum::<f64>();
    let logdet = (d - k) as f64 * noise.ln() + logdet_m;
    let value =
        -0.5 * (n as f64 * (d as f64 * (2.0 * std::f64::consts::PI).ln() + logdet) + quadratic);
    if value.is_finite() {
        Ok(value)
    } else {
        Err(PpcaError::NumericalFailure)
    }
}
