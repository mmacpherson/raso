//! Probabilistic PCA (Tipping & Bishop 1999): closed-form maximum likelihood
//! by default, expectation maximization on request.

use crate::Progress;
use crate::linalg::{solver_error, symmetric_eigen, symmetric_eigen_descending_observed};
use crate::progress::{Checkpoints, Observe, Phase, Silent, Total, Watch};
use ndarray::{Array1, Array2, ArrayView2};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::ops::ControlFlow;
use thiserror::Error;

/// Invalid inputs or numerical failure in probabilistic PCA.
#[derive(Debug, Clone, PartialEq, Error)]
#[non_exhaustive]
pub enum PpcaError {
    /// The observer passed to a `fit_with` method asked to stop before the
    /// fit had a usable model.
    #[error("the fit was stopped before it had a usable model")]
    Interrupted,

    /// Input has fewer than two samples or zero features.
    #[error("PPCA requires at least two samples and one feature")]
    InvalidShape,
    /// `n_components` is zero, at least `n_features`, or at least `n_samples`.
    #[error(
        "n_components must be positive, less than n_features, and less than n_samples, got {0}"
    )]
    InvalidComponents(usize),
    /// `max_iter` is zero or `tol` is not finite and positive.
    #[error("max_iter must be positive and tol must be finite and positive")]
    InvalidOptimization,
    /// Input contains NaN or infinite values.
    #[error("input contains a non-finite value")]
    NonFiniteInput,
    #[error("input has {got} features, expected {expected}")]
    /// Input has the wrong number of columns: features for `transform`,
    /// components for `inverse_transform` and `observation_mean`.
    FeatureMismatch {
        /// Required number of columns.
        expected: usize,
        /// Number of columns in the input.
        got: usize,
    },
    /// A likelihood, parameter or output is not finite in `f64`.
    #[error("numerical result is outside the finite f64 range")]
    NumericalOverflow,
    /// The fitted noise variance is not positive or the latent covariance
    /// `W'W + noise I` is not positive definite.
    #[error("fitted noise variance or latent covariance is not positive definite")]
    NotPositiveDefinite,
    /// The symmetric eigensolver did not converge.
    #[error("symmetric eigensolver did not converge")]
    NoConvergence,
}

/// How [`Ppca`] estimates its parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum PpcaSolver {
    /// Closed-form maximum-likelihood solution from an eigendecomposition
    /// (Tipping & Bishop 1999, equations 7–8), subject to the documented noise
    /// floor. It takes the same covariance/Gram approach as
    /// [`Pca`](crate::projection::pca::Pca) and shares its accuracy limits. Diagonalizes a `min(n, d)`-square matrix:
    /// `O(n*d*min(n, d))` work to form it, `O(min(n, d)^2)` extra storage and
    /// `O(min(n, d)^3)` per Jacobi sweep. Ignores `max_iter`, `tol` and
    /// `random_state`.
    #[default]
    ClosedForm,
    /// Expectation maximization (Appendix B, equations 25–28). Never forms a
    /// square matrix larger than `k × k`: an iteration costs
    /// `O(n*d*k + (n+d)*k*k + k*k*k)`. Prefer it when both `n` and `d` are large.
    ///
    /// A component whose variance equals the noise variance converges only
    /// sublinearly: its loading shrinks toward zero without reaching the
    /// noise-level cutoff within a practical `max_iter`, and then
    /// [`PpcaModel::stop_reason`] reports `MaxIter`. The closed form is exact there.
    Em,
}

/// Why a fit stopped. The closed-form solver always reports `Converged`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum PpcaStop {
    /// The parameters are within `tol` of their limit (see [`Ppca::tol`]).
    Converged,
    /// EM stopped making progress at rounding level before reaching `tol`,
    /// or a rounding error produced a likelihood decrease. The last accepted
    /// iterate is kept; it is as accurate as EM can make it in `f64`.
    Stalled,
    /// `max_iter` EM iterations ran without reaching `tol`.
    MaxIter,
    /// An observer stopped EM (see [`Ppca::fit_with`]) while it would have
    /// continued. A stop on an update that converged, stalled or used the
    /// last allowed iteration keeps that reason instead.
    Stopped,
}

/// A fitted probabilistic PCA, returned by [`Ppca::fit`]: the mean, loadings
/// and noise variance, with the fit's diagnostics.
#[derive(Clone, Debug)]
pub struct PpcaModel {
    mean: Array1<f64>,
    components: Array2<f64>,
    posterior: Array2<f64>,
    /// `(W'W)^+ M W'` as `(n_components, n_features)` rows, original units.
    reconstruction: Array2<f64>,
    scale: f64,
    noise_variance: f64,
    history: Array1<f64>,
    solver: PpcaSolver,
    stop: PpcaStop,
    n_iter: usize,
    stopped_early: bool,
}

/// Probabilistic PCA with an isotropic Gaussian observation-noise model.
///
/// By default the maximum-likelihood parameters are computed in closed form
/// from the eigendecomposition of the sample covariance with divisor `n`
/// ([`PpcaSolver::ClosedForm`]). The divisor is `n` because these are
/// maximum-likelihood estimates; [`Pca`](super::Pca) reports variances with
/// the unbiased divisor `n - 1`, as do scikit-learn's `PCA` and
/// `MultivariateStats.jl`'s `PPCA`, so their PPCA covariance and noise are
/// `n / (n - 1)` times raso's. [`PpcaSolver::Em`] fits the same model by
/// expectation maximization without forming any feature-by-feature or
/// sample-by-sample matrix, for inputs where both dimensions are large;
/// its initialization is reproducible and does not require operating-system
/// entropy.
///
/// `components()` contains loading vectors as rows, not orthonormal PCA axes.
/// `transform()` returns posterior latent means `M^-1 W'(x - mean)` with
/// `M = W'W + noise I`. `inverse_transform()` is the optimal reconstruction
/// from them (section 3.4), so `inverse_transform(transform(x))` is the
/// orthogonal projection of `x` onto the fitted principal subspace, as with
/// PCA. [`PpcaModel::observation_mean`] is the generative mapping `W z + mean`,
/// which applied to posterior means shrinks toward the mean.
///
/// To keep constant/rank-deficient data well-defined, noise variance has a
/// floor of `1e-10 * max_abs_centered_input^2` (or `1e-10` for constant data)
/// in both solvers. EM's iteration limit returns the last accepted model even
/// if the tolerance has not been reached; [`PpcaModel::stop_reason`] and
/// [`PpcaModel::converged`] report which happened.
///
/// Reference: Tipping & Bishop (1999), section 3.2 and Appendix B.
#[derive(Clone, Debug)]
pub struct Ppca {
    n_components: usize,
    max_iter: usize,
    tol: f64,
    seed: u64,
    solver: PpcaSolver,
}

impl Default for Ppca {
    fn default() -> Self {
        Self::new()
    }
}

/// Consecutive EM iterations without a new smallest parameter step, once
/// steps are at rounding level, before EM is declared stalled.
const STALL_WINDOW: usize = 20;
/// Relative parameter steps below this are treated as rounding level.
const STALL_STEP: f64 = 1e-8;
/// Relative likelihood decrease tolerated as rounding error in an EM update.
const LIKELIHOOD_SLACK: f64 = 1e-10;

impl Ppca {
    /// Create a closed-form PPCA with two components, `max_iter`
    /// 500, `tol` 1e-6 and seed 0.
    pub fn new() -> Self {
        Self {
            n_components: 2,
            max_iter: 500,
            tol: 1e-6,
            seed: 0,
            solver: PpcaSolver::ClosedForm,
        }
    }

    /// Set the latent dimensionality (default 2), less than both `n_features`
    /// and `n_samples` (validated when fitting).
    #[must_use]
    pub fn n_components(mut self, value: usize) -> Self {
        self.n_components = value;
        self
    }

    /// Parameter estimation method; [`PpcaSolver::ClosedForm`] by default.
    #[must_use]
    pub fn solver(mut self, value: PpcaSolver) -> Self {
        self.solver = value;
        self
    }

    /// EM iteration limit. Validated (must be positive) for every solver,
    /// but only EM uses it.
    #[must_use]
    pub fn max_iter(mut self, value: usize) -> Self {
        self.max_iter = value;
        self
    }

    /// EM bound on the remaining relative parameter error.
    ///
    /// Each iteration's step is the larger of
    /// `||W_new - W_old||_F / sqrt(||W_new||_F^2 + d * noise_new)` and
    /// `|noise_new - noise_old| / noise_new`. With `r` the ratio of the last two
    /// steps, EM converges once `r < 1` and `step * max(1, r / (1 - r)) <= tol`:
    /// the step itself and the geometric-series estimate of the distance still
    /// to travel are both within `tol`. Validated (finite and positive) for
    /// every solver, but only EM uses it.
    #[must_use]
    pub fn tol(mut self, value: f64) -> Self {
        self.tol = value;
        self
    }

    /// Seed for EM's random initial loadings; unused by the closed form.
    #[must_use]
    pub fn random_state(mut self, value: u64) -> Self {
        self.seed = value;
        self
    }

    /// Fit and return the posterior latent means of the training samples:
    /// [`fit`](Self::fit) followed by [`PpcaModel::transform`] on the same
    /// rows.
    pub fn fit_transform(&self, data: ArrayView2<'_, f64>) -> Result<Array2<f64>, PpcaError> {
        self.fit(data)?.transform(data)
    }

    /// [`fit_transform`](Self::fit_transform) with an observer, as
    /// [`fit_with`](Self::fit_with).
    pub fn fit_transform_with<F>(
        &self,
        data: ArrayView2<'_, f64>,
        observer: F,
    ) -> Result<Array2<f64>, PpcaError>
    where
        F: FnMut(&Progress) -> ControlFlow<()>,
    {
        self.fit_with(data, observer)?.transform(data)
    }

    /// Fit the model with the configured solver.
    pub fn fit(&self, data: ArrayView2<'_, f64>) -> Result<PpcaModel, PpcaError> {
        self.fit_observed(data, &mut Checkpoints::new(Silent))
    }

    /// [`fit`](Self::fit), calling `observer` with [`Progress`] at
    /// each checkpoint: for the closed form, one `Eigensolver` segment per Jacobi sweep; for EM, one `Optimization` segment whose units are accepted updates, at most `max_iter`, with the log-likelihood (as in [`log_likelihood_history`](PpcaModel::log_likelihood_history)) as the objective.
    ///
    /// If the observer returns `ControlFlow::Break(())` before a model exists
    /// (the closed form, or EM before its first accepted update), the fit
    /// returns [`PpcaError::Interrupted`]. During EM it returns the model at
    /// the last accepted update, with [`stopped_early`](PpcaModel::stopped_early)
    /// true. Its [`stop_reason`](PpcaModel::stop_reason) is what EM had
    /// reached at that update (`Converged`, `Stalled`, or `MaxIter` on the
    /// last allowed update), and [`PpcaStop::Stopped`] only if EM would have
    /// continued; so [`converged`](PpcaModel::converged) keeps its meaning. A
    /// stopped EM fit equals a fit with `max_iter` set to its
    /// [`n_iter`](PpcaModel::n_iter), apart from these two diagnostics. With
    /// an observer that always continues, the result is bit-identical to
    /// `fit`.
    ///
    /// [`Progress`]: crate::Progress
    pub fn fit_with<F>(
        &self,
        data: ArrayView2<'_, f64>,
        observer: F,
    ) -> Result<PpcaModel, PpcaError>
    where
        F: FnMut(&Progress) -> ControlFlow<()>,
    {
        self.fit_observed(data, &mut Checkpoints::new(Watch(observer)))
    }

    pub(crate) fn fit_observed<O: Observe>(
        &self,
        data: ArrayView2<'_, f64>,
        checkpoints: &mut Checkpoints<O>,
    ) -> Result<PpcaModel, PpcaError> {
        let (n, d) = data.dim();
        let k = self.n_components;
        if n < 2 || d == 0 {
            return Err(PpcaError::InvalidShape);
        }
        if k == 0 || k >= d || k >= n {
            return Err(PpcaError::InvalidComponents(k));
        }
        if self.max_iter == 0 || !self.tol.is_finite() || self.tol <= 0.0 {
            return Err(PpcaError::InvalidOptimization);
        }
        check_finite(data)?;
        let (mean, centered, scale) = center_scaled(data)?;
        // Noise floor in scaled units: 1e-10 * max_abs_centered_input^2.
        let floor = 1e-10;
        let jacobian = n as f64 * d as f64 * scale.ln();
        let fit = match self.solver {
            PpcaSolver::ClosedForm => {
                let (w, noise) = closed_form(&centered, k, floor, checkpoints)?;
                let value = likelihood(&centered, &w, noise)?;
                EmFit {
                    w,
                    noise,
                    history: vec![value],
                    stop: PpcaStop::Converged,
                    n_iter: 0,
                    stopped_early: false,
                }
            }
            PpcaSolver::Em => self.em(&centered, floor, jacobian, checkpoints)?,
        };
        // Finalisation from here on is unobserved: after a stop it must still
        // run, and an observed solver would stop again at once.
        let EmFit {
            w,
            noise,
            history,
            stop,
            n_iter,
            stopped_early,
        } = fit;
        let history: Array1<f64> = history.into_iter().map(|v| v - jacobian).collect();
        // One noise-level rule for every method: the largest variance is the
        // largest W'W eigenvalue plus the noise (exact for the closed form).
        let largest_variance = symmetric_eigen(w.t().dot(&w))
            .map_err(|_| PpcaError::NoConvergence)?
            .0
            .iter()
            .fold(0.0_f64, |m, &v| m.max(v))
            + noise;
        let tolerance = noise_level_tolerance(n, d, largest_variance);
        let w = match self.solver {
            PpcaSolver::ClosedForm => w,
            PpcaSolver::Em => drop_noise_directions(&w, tolerance)?,
        };
        let (inv_m, _) = inverse_spd(&latent_covariance(&w, noise))?;
        let posterior = inv_m.dot(&w.t());
        let components = w.t().mapv(|v| v * scale);
        let reconstruction = optimal_reconstruction(&w, noise, tolerance)?.dot(&components);
        let noise_std = noise.sqrt() * scale;
        let noise_variance = noise_std * noise_std;
        if noise_variance.is_finite() && noise_variance <= 0.0 {
            return Err(PpcaError::NotPositiveDefinite);
        }
        if !noise_variance.is_finite()
            || !components.iter().all(|v| v.is_finite())
            || !reconstruction.iter().all(|v| v.is_finite())
            || !history.iter().all(|v| v.is_finite())
        {
            return Err(PpcaError::NumericalOverflow);
        }
        Ok(PpcaModel {
            mean,
            components,
            posterior,
            reconstruction,
            scale,
            noise_variance,
            history,
            solver: self.solver,
            stop,
            n_iter,
            stopped_early,
        })
    }

    /// EM on scale-normalized centered data; history is in normalized units.
    fn em<O: Observe>(
        &self,
        centered: &Array2<f64>,
        floor: f64,
        jacobian: f64,
        checkpoints: &mut Checkpoints<O>,
    ) -> Result<EmFit, PpcaError> {
        let (n, d) = centered.dim();
        let k = self.n_components;
        let total: f64 = centered.iter().map(|v| v * v).sum();
        let mut noise = (total / (n * d) as f64 * 0.5).max(floor);
        let init_scale = (total / (n * d * k) as f64).sqrt();
        let mut rng = ChaCha8Rng::seed_from_u64(self.seed);
        let mut w = Array2::from_shape_fn((d, k), |_| (rng.random::<f64>() - 0.5) * init_scale);
        let mut current = likelihood(centered, &w, noise)?;
        let mut history = vec![current];
        let mut stop = PpcaStop::MaxIter;
        let mut n_iter = 0;
        let mut previous_step = f64::NAN;
        let mut smallest_step = f64::INFINITY;
        let mut without_progress = 0;
        let mut stopped_early = false;
        // A stop at the entry comes before any accepted update: no model.
        checkpoints
            .enter(Phase::Optimization, Total::AtMost(self.max_iter))
            .map_err(|_| PpcaError::Interrupted)?;
        for _ in 0..self.max_iter {
            let EmUpdate {
                w: next_w,
                noise: next_noise,
                likelihood: next,
                gram,
            } = em_update(centered, &w, noise, floor)?;
            // An EM update cannot lower the likelihood; a decrease beyond
            // rounding means f64 can no longer resolve the update.
            if next < current - LIKELIHOOD_SLACK * (1.0 + current.abs()) {
                stop = PpcaStop::Stalled;
                break;
            }
            let w_change = (&next_w - &w).iter().map(|v| v * v).sum::<f64>().sqrt();
            let w_size = (gram.diag().sum() + d as f64 * next_noise).sqrt();
            let step = (w_change / w_size).max((next_noise - noise).abs() / next_noise);
            w = next_w;
            noise = next_noise;
            current = next;
            history.push(current);
            n_iter += 1;

            // The ratio of successive steps estimates EM's linear rate; the
            // first step has no predecessor and cannot converge on its own.
            let rate = step / previous_step;
            previous_step = step;
            // This update's own termination test comes first, so a stop at
            // its checkpoint keeps the reason EM had reached.
            let mut ending = None;
            if step == 0.0
                || (n_iter > 1 && rate < 1.0 && step * (rate / (1.0 - rate)).max(1.0) <= self.tol)
            {
                ending = Some(PpcaStop::Converged);
            } else if step < smallest_step {
                smallest_step = step;
                without_progress = 0;
            } else if smallest_step <= STALL_STEP {
                without_progress += 1;
                if without_progress >= STALL_WINDOW {
                    ending = Some(PpcaStop::Stalled);
                }
            }
            if let Some(reason) = ending {
                stop = reason;
            }
            if checkpoints.step_with(Some(current - jacobian)).is_err() {
                stopped_early = true;
                if ending.is_none() && n_iter < self.max_iter {
                    stop = PpcaStop::Stopped;
                }
                break;
            }
            if ending.is_some() {
                break;
            }
        }
        if history.len() == 1 {
            history.push(current);
        }
        Ok(EmFit {
            w,
            noise,
            history,
            stop,
            n_iter,
            stopped_early,
        })
    }
}

impl PpcaModel {
    /// Training feature means.
    pub fn mean(&self) -> &Array1<f64> {
        &self.mean
    }

    /// Loading vectors as `(n_components, n_features)` rows.
    ///
    /// The closed form returns `U (L - noise I)^(1/2)` with `U` the leading
    /// covariance eigenvectors, each signed so its largest-magnitude entry is
    /// positive. EM's loadings are that up to an arbitrary latent rotation.
    pub fn components(&self) -> &Array2<f64> {
        &self.components
    }

    /// Fitted isotropic noise variance, in squared input units.
    pub fn noise_variance(&self) -> f64 {
        self.noise_variance
    }

    /// Total log likelihood. For EM: at initialization, then after each
    /// accepted update (non-decreasing up to rounding). For the closed form:
    /// one entry, the maximized likelihood.
    pub fn log_likelihood_history(&self) -> &Array1<f64> {
        &self.history
    }

    /// The solver that produced the fitted model.
    pub fn solver_used(&self) -> PpcaSolver {
        self.solver
    }

    /// Why the fit stopped.
    pub fn stop_reason(&self) -> PpcaStop {
        self.stop
    }

    /// Whether the fit reached its tolerance (always for the closed form).
    pub fn converged(&self) -> bool {
        self.stop == PpcaStop::Converged
    }

    /// Accepted EM updates; zero for the closed form.
    pub fn n_iter(&self) -> usize {
        self.n_iter
    }

    /// Whether an observer stopped the EM fit (see [`Ppca::fit_with`]);
    /// always false for the closed form.
    pub fn stopped_early(&self) -> bool {
        self.stopped_early
    }

    /// Posterior latent means `M^-1 W'(x - mean)`, shape
    /// `(n_samples, n_components)`.
    pub fn transform(&self, data: ArrayView2<'_, f64>) -> Result<Array2<f64>, PpcaError> {
        check_columns(data, self.mean.len())?;
        let centered = Array2::from_shape_fn(data.dim(), |(i, j)| {
            (data[[i, j]] - self.mean[j]) / self.scale
        });
        checked_output(centered.dot(&self.posterior.t()))
    }

    /// Optimal reconstruction of observations from posterior latent means:
    /// `W (W'W)^+ M z + mean` (Tipping & Bishop 1999, section 3.4; the same as
    /// MultivariateStats.jl `reconstruct`). Applied to `transform(x)` it gives
    /// the orthogonal projection of `x` onto the span of the loadings, which is
    /// the PCA reconstruction with the same number of components.
    ///
    /// A component is at the noise level when its variance exceeds the noise
    /// variance by at most `max(n_samples, n_features) * EPSILON` times the
    /// largest component variance (the eigenvalues of `W'W` are those
    /// excesses). The fit removes such loadings: the closed form sets the
    /// column to exactly zero, and EM projects the direction out of `W`. So
    /// [`transform`](Self::transform) gives them a zero coordinate,
    /// [`observation_mean`](Self::observation_mean) adds nothing along them,
    /// and here `(W'W)^+` is a pseudo-inverse with the same cutoff: the
    /// projection is onto the remaining, lower-dimensional span and that axis
    /// is not recovered. The rule compares eigenvalues, not loading entries,
    /// so it gives the same result for any rotation of the data.
    pub fn inverse_transform(&self, data: ArrayView2<'_, f64>) -> Result<Array2<f64>, PpcaError> {
        check_columns(data, self.reconstruction.nrows())?;
        add_mean(data.dot(&self.reconstruction), &self.mean)
    }

    /// Mean of the model's observation distribution at latent points:
    /// `E[x | z] = W z + mean` (Tipping & Bishop 1999, equation 2).
    ///
    /// This is the generative mapping, not an inverse of [`PpcaModel::transform`]:
    /// on posterior means it shrinks coordinate `i` toward the mean by
    /// `1 - noise / lambda_i` (with closed-form loadings), so repeating the
    /// pair converges to the mean. Use [`PpcaModel::inverse_transform`] to
    /// reconstruct observations.
    pub fn observation_mean(&self, latent: ArrayView2<'_, f64>) -> Result<Array2<f64>, PpcaError> {
        check_columns(latent, self.components.nrows())?;
        add_mean(latent.dot(&self.components), &self.mean)
    }
}

/// One EM update of the loadings and noise variance on scale-normalized
/// centred data (Tipping & Bishop 1999, Appendix B, equations 27-28).
#[derive(Debug)]
struct EmUpdate {
    /// Updated loadings `W`, `(n_features, n_components)`.
    w: Array2<f64>,
    /// Updated noise variance, at least the floor.
    noise: f64,
    /// Log likelihood at the updated parameters.
    likelihood: f64,
    /// `W'W` of the updated loadings.
    gram: Array2<f64>,
}

#[inline]
fn em_update(
    centered: &Array2<f64>,
    w: &Array2<f64>,
    noise: f64,
    floor: f64,
) -> Result<EmUpdate, PpcaError> {
    let (n, d) = centered.dim();
    let (inv_m, _) = inverse_spd(&latent_covariance(w, noise))?;
    let z = centered.dot(w).dot(&inv_m);
    let mut second = z.t().dot(&z);
    second.scaled_add(n as f64 * noise, &inv_m);
    let (inverse_second, _) = inverse_spd(&second)?;
    let next_w = centered.t().dot(&z).dot(&inverse_second);

    // Eq. 28 written as residual SSE plus posterior covariance trace.
    // This avoids subtracting two almost equal large squared norms.
    let residual = centered - &z.dot(&next_w.t());
    let residual_ss: f64 = residual.iter().map(|v| v * v).sum();
    let gram = next_w.t().dot(&next_w);
    let uncertainty = (&gram * &inv_m).sum() * n as f64 * noise;
    let next_noise = ((residual_ss + uncertainty) / (n * d) as f64).max(floor);
    let next = likelihood(centered, &next_w, next_noise)?;
    Ok(EmUpdate {
        w: next_w,
        noise: next_noise,
        likelihood: next,
        gram,
    })
}

fn add_mean(mut result: Array2<f64>, mean: &Array1<f64>) -> Result<Array2<f64>, PpcaError> {
    for mut row in result.rows_mut() {
        row += mean;
    }
    checked_output(result)
}

/// `(W'W)^+ M` with `M = W'W + noise I`, transposed so that rows multiply the
/// loading rows. Computed as `P + noise (W'W)^+`, where `P` projects onto the
/// latent directions retained by the pseudo-inverse. Rotation invariant: for
/// `W R` with `R` orthogonal the reconstruction `W (W'W)^+ M z` is unchanged
/// because posterior means rotate to `R' z`.
fn optimal_reconstruction(
    w: &Array2<f64>,
    noise: f64,
    cutoff: f64,
) -> Result<Array2<f64>, PpcaError> {
    let k = w.ncols();
    let gram = w.t().dot(w);
    let (values, vectors) = symmetric_eigen(gram).map_err(|_| PpcaError::NoConvergence)?;
    let mut result = Array2::<f64>::zeros((k, k));
    for (j, &value) in values.iter().enumerate() {
        if value <= cutoff {
            continue;
        }
        let weight = 1.0 + noise / value;
        let v = vectors.column(j);
        for a in 0..k {
            for b in 0..k {
                result[[a, b]] += weight * v[a] * v[b];
            }
        }
    }
    // Symmetric, so it is its own transpose.
    Ok(result)
}

/// Largest excess of an eigenvalue over the noise variance that is treated as
/// zero: `max(n, d) * EPSILON * largest_variance`, in the units of the
/// sample covariance.
///
/// This is the rank tolerance LAPACK-based `pinv`/`matrix_rank` use for the
/// singular values of the `n x d` data, carried over to the covariance
/// spectrum: rounding in forming and diagonalizing the covariance perturbs
/// every eigenvalue by up to a small multiple of `EPSILON * largest_variance`,
/// with a growth factor bounded by the summation length and the dimension. A
/// component whose variance exceeds the noise variance by less than that
/// cannot be told apart from one that equals it, and its direction within the
/// noise subspace is arbitrary. The comparison is between eigenvalues, so it
/// is invariant under rotation of the data.
fn noise_level_tolerance(n: usize, d: usize, largest_variance: f64) -> f64 {
    n.max(d) as f64 * f64::EPSILON * largest_variance
}

/// Removes latent directions of `w` whose `W'W` eigenvalue (a component's
/// variance in excess of the noise) is within `tolerance` of zero, leaving
/// `W` unchanged when none are. The closed form applies the same rule to its
/// eigenvalues directly; this is for EM, whose loadings are not orthogonal.
fn drop_noise_directions(w: &Array2<f64>, tolerance: f64) -> Result<Array2<f64>, PpcaError> {
    let k = w.ncols();
    let (values, vectors) = symmetric_eigen(w.t().dot(w)).map_err(|_| PpcaError::NoConvergence)?;
    if values.iter().all(|&v| v > tolerance) {
        return Ok(w.clone());
    }
    let mut keep = Array2::<f64>::zeros((k, k));
    for (j, &value) in values.iter().enumerate() {
        if value <= tolerance {
            continue;
        }
        let v = vectors.column(j);
        for a in 0..k {
            for b in 0..k {
                keep[[a, b]] += v[a] * v[b];
            }
        }
    }
    Ok(w.dot(&keep))
}

fn check_columns(data: ArrayView2<'_, f64>, expected: usize) -> Result<(), PpcaError> {
    if data.ncols() != expected {
        return Err(PpcaError::FeatureMismatch {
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
        Err(PpcaError::NumericalOverflow)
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
        return Err(PpcaError::NumericalOverflow);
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
                if !value.is_finite() {
                    return Err(PpcaError::NumericalOverflow);
                }
                if value <= 0.0 {
                    return Err(PpcaError::NotPositiveDefinite);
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
        Err(PpcaError::NumericalOverflow)
    }
}

struct EmFit {
    w: Array2<f64>,
    noise: f64,
    history: Vec<f64>,
    stop: PpcaStop,
    n_iter: usize,
    stopped_early: bool,
}

/// Tipping & Bishop (1999) equations 7–8 with divisor `n` on centered data:
/// `noise` is the mean discarded covariance eigenvalue (floored) and
/// `W = U_k (L_k - noise I)^(1/2)`, with columns whose eigenvalue does not
/// exceed the noise set to zero. When `n < d` the nonzero spectrum comes from
/// the `n × n` Gram matrix and `U` from `X' V`.
fn closed_form<O: Observe>(
    x: &Array2<f64>,
    k: usize,
    floor: f64,
    checkpoints: &mut Checkpoints<O>,
) -> Result<(Array2<f64>, f64), PpcaError> {
    let (n, d) = x.dim();
    let use_gram = n < d;
    let square = if use_gram {
        x.dot(&x.t())
    } else {
        x.t().dot(x)
    } / n as f64;
    let (values, vectors) = symmetric_eigen_descending_observed(square, checkpoints)
        .map_err(solver_error(PpcaError::NoConvergence))?;
    // Eigenvalues of a Gram matrix are nonnegative; clip rounding below zero.
    // With the Gram matrix the d - n remaining covariance eigenvalues are zero.
    let discarded: f64 = values.iter().skip(k).map(|v| v.max(0.0)).sum();
    let noise = (discarded / (d - k) as f64).max(floor);
    let tolerance = noise_level_tolerance(n, d, values[0].max(0.0));
    let mut w = Array2::<f64>::zeros((d, k));
    for j in 0..k {
        let excess = values[j] - noise;
        if excess <= tolerance {
            continue;
        }
        let mut axis = if use_gram {
            x.t().dot(&vectors.column(j))
        } else {
            vectors.column(j).to_owned()
        };
        let norm = axis.dot(&axis).sqrt();
        if norm == 0.0 || !norm.is_finite() {
            continue;
        }
        let pivot = axis
            .iter()
            .copied()
            .reduce(|a, b| if b.abs() > a.abs() { b } else { a })
            .unwrap_or(1.0);
        let factor = excess.sqrt() / norm * pivot.signum();
        axis.mapv_inplace(|v| v * factor);
        w.column_mut(j).assign(&axis);
    }
    Ok((w, noise))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Covariance diag(9, 4, 4, 4) with divisor n: the second component sits
    /// exactly at the noise variance 4.
    fn degenerate() -> Array2<f64> {
        Array2::from_shape_fn((8, 4), |(i, j)| {
            let amplitude = if j == 0 { 6.0 } else { 4.0 };
            match (i / 2 == j, i % 2) {
                (false, _) => 0.0,
                (true, 0) => amplitude,
                (true, _) => -amplitude,
            }
        })
    }

    /// A deterministic rotation: Givens rotations in every coordinate plane
    /// with angles drawn from `seed`.
    fn rotation(seed: usize) -> Array2<f64> {
        let mut r = Array2::<f64>::eye(4);
        let mut angle = 0.37 + seed as f64 * 0.731;
        for p in 0..4 {
            for q in (p + 1)..4 {
                angle = (angle * 1.618_033_988_75 + 0.5).rem_euclid(std::f64::consts::TAU);
                let (s, c) = angle.sin_cos();
                let mut g = Array2::<f64>::eye(4);
                g[[p, p]] = c;
                g[[q, q]] = c;
                g[[p, q]] = -s;
                g[[q, p]] = s;
                r = r.dot(&g);
            }
        }
        r
    }

    #[test]
    fn noise_level_component_is_left_out_under_rotation() {
        let base = degenerate();
        for seed in 0..500 {
            let r = rotation(seed);
            let x = base.dot(&r.t());
            let model = Ppca::new();
            let z = model.fit_transform(x.view()).unwrap();
            let model = model.fit(x.view()).unwrap();
            let w = model.components();
            assert!(w.row(1).iter().all(|&v| v == 0.0), "seed {seed}: {w}");
            assert!(z.column(1).iter().all(|&v| v == 0.0), "seed {seed}");
            let rebuilt = model.inverse_transform(z.view()).unwrap().dot(&r);
            let shrunk = model.observation_mean(z.view()).unwrap().dot(&r);
            for ((i, j), &v) in base.indexed_iter() {
                let kept = if j == 0 { v } else { 0.0 };
                assert!((rebuilt[[i, j]] - kept).abs() <= 1e-12, "seed {seed}");
                assert!(
                    (shrunk[[i, j]] - kept * 5.0 / 9.0).abs() <= 1e-12,
                    "seed {seed}"
                );
            }
        }
    }

    #[test]
    fn closed_form_classifies_both_sides_of_the_noise_cutoff() {
        // The covariance's leading eigenvalue is 9 and its discarded
        // eigenvalues are 4. Multiplying the second standard deviation by
        // 1 + u gives a variance excess near 8u, against a cutoff of 72 eps.
        for (ulps, keep) in [(4., false), (32., true)] {
            let mut x = degenerate();
            let factor = 1. + ulps * f64::EPSILON;
            x.column_mut(1).mapv_inplace(|value| value * factor);
            let model = Ppca::new().fit(x.view()).unwrap();
            let scores = model.transform(x.view()).unwrap();
            let rebuilt = model.inverse_transform(scores.view()).unwrap();
            assert_eq!(scores.dim(), (8, 2));
            assert_eq!(model.components().row(1).iter().any(|&v| v != 0.), keep);
            for ((i, j), &value) in x.indexed_iter() {
                let expected = if j == 0 || (j == 1 && keep) {
                    value
                } else {
                    0.
                };
                assert!((rebuilt[[i, j]] - expected).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn em_finalization_classifies_both_sides_of_the_noise_cutoff() {
        // W'W + noise I has largest variance 9. Use orthogonal loadings
        // to set each small W'W eigenvalue independently of the solver.
        let cutoff = 72. * f64::EPSILON;
        for (factor, keep) in [(0.5, false), (2., true)] {
            let variance = factor * cutoff;
            let w = ndarray::array![[5.0_f64.sqrt(), 0.], [0., variance.sqrt()]];
            let dropped = drop_noise_directions(&w, cutoff).unwrap();
            let reconstruction = optimal_reconstruction(&w, 4., cutoff).unwrap();
            assert!((reconstruction[[0, 0]] - 1.8).abs() < 1e-14);
            if keep {
                assert_eq!(dropped, w);
                let expected = 1. + 4. / variance;
                assert!((reconstruction[[1, 1]] / expected - 1.).abs() < 1e-14);
            } else {
                assert!(dropped.column(1).iter().all(|&v| v == 0.));
                assert!(reconstruction.row(1).iter().all(|&v| v == 0.));
            }
        }
    }

    #[test]
    fn tolerance_scales_with_spectrum_and_size() {
        assert_eq!(noise_level_tolerance(8, 4, 9.0), 8.0 * f64::EPSILON * 9.0);
        assert_eq!(noise_level_tolerance(3, 50, 1.0), 50.0 * f64::EPSILON);
    }
}

#[cfg(test)]
mod step_tests {
    use super::*;
    use ndarray::array;

    /// Sample covariance (divisor n) diag(2, 0.5).
    fn cross() -> Array2<f64> {
        array![[2.0, 0.0], [-2.0, 0.0], [0.0, 1.0], [0.0, -1.0]]
    }

    /// With one component every matrix inverse in equations 27-28 is a scalar,
    /// so the update has a closed value: from W = (1, 1), noise 1, M = 3,
    /// W' = SW / (noise + W'SW / M) = (12/11, 3/11) and
    /// noise' = (tr S - SW . W' / M) / 2 = 19/22.
    #[test]
    fn one_update_matches_the_hand_computed_values() {
        let step = em_update(&cross(), &array![[1.0], [1.0]], 1.0, 1e-12).unwrap();
        let (a, b, noise) = (12.0 / 11.0, 3.0 / 11.0, 19.0 / 22.0);
        assert!((step.w[[0, 0]] - a).abs() < 1e-14, "{}", step.w);
        assert!((step.w[[1, 0]] - b).abs() < 1e-14, "{}", step.w);
        assert!((step.noise - noise).abs() < 1e-14, "{}", step.noise);
        let g: f64 = a * a + b * b;
        assert!((step.gram[[0, 0]] - g).abs() < 1e-14);
        // Gaussian log likelihood with C = W W' + noise I, by the determinant
        // lemma and the Sherman-Morrison formula.
        let log_det = noise.ln() + (noise + g).ln();
        let trace = 2.5 / noise - (2.0 * a * a + 0.5 * b * b) / (noise * (noise + g));
        let want = -2.0 * (2.0 * (2.0 * std::f64::consts::PI).ln() + log_det + trace);
        assert!(
            (step.likelihood - want).abs() < 1e-12,
            "{}",
            step.likelihood
        );
    }

    /// The maximum-likelihood solution is a fixed point: W = sqrt(2 - 0.5) e1,
    /// noise 0.5.
    #[test]
    fn the_maximum_likelihood_solution_is_a_fixed_point() {
        let w = array![[1.5_f64.sqrt()], [0.0]];
        let step = em_update(&cross(), &w, 0.5, 1e-12).unwrap();
        assert!((step.w[[0, 0]] - w[[0, 0]]).abs() < 1e-14);
        assert!(step.w[[1, 0]].abs() < 1e-14);
        assert!((step.noise - 0.5).abs() < 1e-14);
    }

    #[test]
    fn the_updated_noise_does_not_go_below_the_floor() {
        let step = em_update(&cross(), &array![[1.0], [1.0]], 1.0, 3.0).unwrap();
        assert_eq!(step.noise, 3.0);
    }

    #[test]
    fn noise_level_tolerance_scales_with_the_longer_side_and_the_variance() {
        assert_eq!(
            noise_level_tolerance(120, 4, 9.0),
            120.0 * f64::EPSILON * 9.0
        );
        assert_eq!(
            noise_level_tolerance(4, 120, 9.0),
            120.0 * f64::EPSILON * 9.0
        );
        assert_eq!(noise_level_tolerance(7, 7, 0.0), 0.0);
    }
}

impl crate::progress::Interruptible for PpcaError {
    fn interrupted() -> Self {
        Self::Interrupted
    }
}
