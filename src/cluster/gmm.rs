//! Gaussian mixture maximum-likelihood estimation by expectation maximization.
use super::common::{validate_data, validate_predict};
use super::{ClusterError, KMeans};
use crate::Progress;
use crate::cluster::kmeans::Role;
use crate::progress::{
    Checkpoints, Halt, Inner, Observe, Phase, Restart, Silent, Total, Watch, settle,
};
use ndarray::{Array1, Array2, Array3, ArrayView2};
use std::ops::ControlFlow;

/// Covariance constraints for a Gaussian mixture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CovarianceType {
    /// One unrestricted covariance matrix per component.
    #[default]
    Full,
    /// One diagonal covariance matrix per component.
    Diag,
    /// One scalar variance per component.
    Spherical,
    /// One unrestricted covariance matrix shared by all components.
    Tied,
}

/// Fitted covariances in the layout implied by the covariance constraint.
#[derive(Clone, Debug)]
pub enum Covariances {
    /// Shape `(components, features, features)`.
    Full(Array3<f64>),
    /// Shape `(components, features)`.
    Diag(Array2<f64>),
    /// Shape `(components,)`.
    Spherical(Array1<f64>),
    /// Shape `(features, features)`.
    Tied(Array2<f64>),
}

/// Initial precision (inverse covariance) parameters, in the layout of the
/// matching [`CovarianceType`]; the same layouts as scikit-learn's
/// `precisions_init`.
#[derive(Clone, Debug)]
pub enum Precisions {
    /// Shape `(components, features, features)`; each symmetric positive definite.
    Full(Array3<f64>),
    /// Shape `(components, features)`; positive.
    Diag(Array2<f64>),
    /// Shape `(components,)`; positive.
    Spherical(Array1<f64>),
    /// Shape `(features, features)`; symmetric positive definite.
    Tied(Array2<f64>),
}

/// Absolute tolerance on `|1 - sum(weights_init)|`, matching scikit-learn's
/// float64 check.
pub const WEIGHTS_SUM_TOLERANCE: f64 = 1e-8;

/// Validated initial parameters, with precisions inverted to covariances.
#[derive(Default)]
struct Init {
    weights: Option<Array1<f64>>,
    means: Option<Array2<f64>>,
    covariances: Option<Covariances>,
}
impl Init {
    fn complete(&self) -> bool {
        self.weights.is_some() && self.means.is_some() && self.covariances.is_some()
    }
}

#[derive(Clone, Debug)]
struct State {
    weights: Array1<f64>,
    means: Array2<f64>,
    covariances: Covariances,
    converged: bool,
    n_iter: usize,
    lower_bound: f64,
}

/// EM Gaussian mixtures with deterministic k-means initialization.
///
/// `reg_covar` is added to each covariance diagonal in the original data
/// units. Positive regularization is recommended for singular or duplicate
/// observations: with `reg_covar` = 0, a component whose covariance collapses
/// onto a single point is a numerical error, and a positive value is the
/// remedy. Each restart uses a deterministic seed derived from
/// `random_state`; the highest final mean log likelihood wins.
///
/// # Stopping rule
///
/// Each fresh EM restart follows scikit-learn 1.9.1's iteration ordering and
/// convergence test: each iteration evaluates the mean log likelihood of the
/// current parameters (E step), updates them (M step), and then stops if
/// that likelihood changed by less than `tol` since the previous iteration.
/// The returned parameters are therefore one M step past the first
/// likelihood change below `tol`. Exhausting `max_iter` returns the
/// parameters after `max_iter` M steps with `converged() == false`, as
/// scikit-learn does (which warns).
///
/// With matching initial parameters, well-conditioned fits agree with
/// scikit-learn numerically, including `n_iter`. Empty components (raso
/// re-anchors an empty component on an observation), degenerate covariance
/// arithmetic and the selection among restarts can differ.
///
/// `lower_bound()` is the mean log likelihood of the returned parameters.
/// scikit-learn's `lower_bound_` is the bound from the E step before the
/// final M step (the value its convergence test last used). The stopping
/// test bounds the previous likelihood change, not the change made by that
/// final M step, so the two values need not be within `tol`. raso reports
/// and ranks restarts by the likelihood of the returned parameters;
/// scikit-learn ranks them by the preceding E step's bound.
/// Unrepresentable model parameters or mixture likelihoods return a numerical
/// error; individual vanishing component densities are allowed.
///
/// # Initial parameters
///
/// [`weights_init`](Self::weights_init), [`means_init`](Self::means_init) and
/// [`precisions_init`](Self::precisions_init) mirror scikit-learn's arguments
/// of the same names. Any parameter not supplied is estimated from the
/// k-means responsibilities of each restart, as in scikit-learn; note that
/// estimated covariances are centred on the k-means means even when
/// `means_init` is given. The supplied parameters are used unchanged by every
/// restart. When all three are supplied every restart would be identical, so
/// the fit runs once regardless of `n_init` (scikit-learn repeats the
/// identical run and keeps the first, which gives the same model).
#[derive(Clone, Debug)]
pub struct GaussianMixture {
    n_components: usize,
    covariance_type: CovarianceType,
    weights_init: Option<Array1<f64>>,
    means_init: Option<Array2<f64>>,
    precisions_init: Option<Precisions>,
    reg_covar: f64,
    max_iter: usize,
    tol: f64,
    n_init: usize,
    random_state: u64,
}

/// A fitted Gaussian mixture, returned by [`GaussianMixture::fit`]: the
/// winning restart's weights, means and covariances with its diagnostics,
/// and [`predict`](Self::predict), [`predict_proba`](Self::predict_proba),
/// [`score_samples`](Self::score_samples), [`aic`](Self::aic) and
/// [`bic`](Self::bic) for new observations.
#[derive(Clone, Debug)]
pub struct GaussianMixtureModel {
    state: State,
    stopped_early: bool,
}

/// How one restart's EM ended.
#[derive(Debug)]
enum Run {
    /// EM reached its own end: a candidate.
    Finished(State),
    /// A stop ended EM after a completed iteration. The candidate is
    /// finalized as usual, and a finalization failure is the fit's ordinary
    /// error: a stopped fit never falls back to another restart.
    Stopped(Result<State, ClusterError>),
}
impl Default for GaussianMixture {
    fn default() -> Self {
        Self::new()
    }
}
impl GaussianMixture {
    /// Construct a one-component, full-covariance model.
    pub fn new() -> Self {
        Self {
            n_components: 1,
            covariance_type: CovarianceType::Full,
            weights_init: None,
            means_init: None,
            precisions_init: None,
            reg_covar: 1e-6,
            max_iter: 100,
            tol: 1e-3,
            n_init: 1,
            random_state: 0,
        }
    }
    /// Set the number of components.
    #[must_use]
    pub fn n_components(mut self, value: usize) -> Self {
        self.n_components = value;
        self
    }
    /// Set the covariance constraint.
    #[must_use]
    pub fn covariance_type(mut self, value: CovarianceType) -> Self {
        self.covariance_type = value;
        self
    }
    /// Set initial component weights, shape `(n_components,)`.
    ///
    /// [`fit`](Self::fit) requires finite entries in `[0, 1]` whose sum is
    /// within [`WEIGHTS_SUM_TOLERANCE`] of one; weights are not renormalized.
    #[must_use]
    pub fn weights_init(mut self, value: Array1<f64>) -> Self {
        self.weights_init = Some(value);
        self
    }
    /// Set initial component means, shape `(n_components, n_features)`, finite.
    #[must_use]
    pub fn means_init(mut self, value: Array2<f64>) -> Self {
        self.means_init = Some(value);
        self
    }
    /// Set initial precisions (inverse covariances).
    ///
    /// The variant must match the covariance type at fit time. Entries must be
    /// finite; diagonal and spherical precisions positive; full and tied
    /// matrices symmetric (`|a_ij - a_ji| <= 1e-8 + 1e-5 |a_ji|`, as in
    /// scikit-learn) and positive definite (Cholesky succeeds on the lower
    /// triangle). Precisions are inverted to covariances before the first
    /// E-step; an inverse outside floating-point range is rejected.
    /// `reg_covar` is not added to the supplied precisions.
    #[must_use]
    pub fn precisions_init(mut self, value: Precisions) -> Self {
        self.precisions_init = Some(value);
        self
    }
    /// Set the nonnegative diagonal covariance regularization.
    ///
    /// With 0, a component that collapses onto a single point returns a
    /// numerical error; a positive value is the remedy.
    #[must_use]
    pub fn reg_covar(mut self, value: f64) -> Self {
        self.reg_covar = value;
        self
    }
    /// Set the positive maximum EM iterations per restart.
    #[must_use]
    pub fn max_iter(mut self, value: usize) -> Self {
        self.max_iter = value;
        self
    }
    /// Set the nonnegative absolute mean log likelihood convergence tolerance.
    #[must_use]
    pub fn tol(mut self, value: f64) -> Self {
        self.tol = value;
        self
    }
    /// Set the positive number of deterministic restarts.
    #[must_use]
    pub fn n_init(mut self, value: usize) -> Self {
        self.n_init = value;
        self
    }
    /// Set the initialization seed.
    #[must_use]
    pub fn random_state(mut self, value: u64) -> Self {
        self.random_state = value;
        self
    }
    /// Fit the mixture, retaining the best restart.
    pub fn fit(&self, data: ArrayView2<'_, f64>) -> Result<GaussianMixtureModel, ClusterError> {
        settle(self.fit_observed(data, &mut Checkpoints::new(Silent)))
    }

    /// [`fit`](Self::fit), calling `observer` with [`Progress`] at each
    /// checkpoint. Each restart (`Progress::restart`, `of` = `n_init`, or 1
    /// when every initial parameter is given) reports its k-means
    /// initialisation as `Initialization` segments, then an `Optimization`
    /// segment of EM iterations, at most `max_iter`. The objective is the
    /// mean log-likelihood of the parameters *entering* each iteration
    /// (computed before its M step), so it lags the returned
    /// [`lower_bound`](GaussianMixtureModel::lower_bound) by one M step.
    ///
    /// If the observer returns `ControlFlow::Break(())`, the fit returns the
    /// restart with the highest lower bound among the finished restarts and
    /// the current one at its last completed EM iteration (an earlier restart
    /// wins a tie), with [`stopped_early`](GaussianMixtureModel::stopped_early)
    /// true; [`n_iter`](GaussianMixtureModel::n_iter) and
    /// [`converged`](GaussianMixtureModel::converged) describe that restart.
    /// A stop in a restart's initialisation never counts as a failed restart.
    /// The stopped restart is finalized as usual (its final E step); if that
    /// fails, the fit returns that ordinary numerical error (such as
    /// [`ClusterError::NumericalError`] or
    /// [`ClusterError::NumericalOverflow`]), not an earlier restart, and
    /// starts no further restart.
    /// With no completed iteration in any restart, it returns
    /// [`ClusterError::Interrupted`]. With an observer that always continues,
    /// the result is bit-identical to `fit`.
    ///
    /// [`Progress`]: crate::Progress
    pub fn fit_with<F>(
        &self,
        data: ArrayView2<'_, f64>,
        observer: F,
    ) -> Result<GaussianMixtureModel, ClusterError>
    where
        F: FnMut(&Progress) -> ControlFlow<()>,
    {
        settle(self.fit_observed(data, &mut Checkpoints::new(Watch(observer))))
    }

    /// [`fit_predict`](Self::fit_predict) with an observer, as
    /// [`fit_with`](Self::fit_with). The model is discarded, and with it
    /// [`stopped_early`](GaussianMixtureModel::stopped_early); use `fit_with`
    /// to read it.
    pub fn fit_predict_with<F>(
        &self,
        data: ArrayView2<'_, f64>,
        observer: F,
    ) -> Result<Array1<i32>, ClusterError>
    where
        F: FnMut(&Progress) -> ControlFlow<()>,
    {
        self.fit_with(data, observer)?.predict(data)
    }

    fn fit_observed<O: Observe>(
        &self,
        data: ArrayView2<'_, f64>,
        checkpoints: &mut Checkpoints<O>,
    ) -> Result<GaussianMixtureModel, Inner<ClusterError>> {
        validate_data(data)?;
        if self.n_components == 0 || self.n_components > data.nrows() {
            return Err(Inner::Failed(ClusterError::InvalidParameter(
                "n_components must be in 1..=n_samples",
            )));
        }
        if self.n_init == 0
            || self.max_iter == 0
            || !self.tol.is_finite()
            || self.tol < 0.
            || !self.reg_covar.is_finite()
            || self.reg_covar < 0.
        {
            return Err(Inner::Failed(ClusterError::InvalidParameter(
                "n_init/max_iter must be positive; tol/reg_covar must be finite and nonnegative",
            )));
        }
        let init = self.validated_init(data.ncols())?;
        let runs = if init.complete() { 1 } else { self.n_init };
        let mut best: Option<State> = None;
        let mut last_error = None;
        let mut stopped = false;
        for restart in 0..runs {
            checkpoints.set_restart(Some(Restart {
                index: restart,
                of: runs,
            }));
            match self.fit_once(
                data,
                self.random_state
                    .wrapping_add((restart as u64).wrapping_mul(0x9e3779b97f4a7c15)),
                &init,
                checkpoints,
            ) {
                Ok(Run::Finished(candidate)) => {
                    if best
                        .as_ref()
                        .is_none_or(|b| candidate.lower_bound > b.lower_bound)
                    {
                        best = Some(candidate);
                    }
                }
                Ok(Run::Stopped(Ok(candidate))) => {
                    if best
                        .as_ref()
                        .is_none_or(|b| candidate.lower_bound > b.lower_bound)
                    {
                        best = Some(candidate);
                    }
                    stopped = true;
                    break;
                }
                // The stopped candidate's finalization failed: that ordinary
                // error is the result, with no further restart and no earlier
                // candidate in its place.
                Ok(Run::Stopped(Err(error))) => {
                    checkpoints.set_restart(None);
                    return Err(Inner::Failed(error));
                }
                // A stop is not a failed restart: no later restart runs.
                Err(Inner::Halt) => {
                    stopped = true;
                    break;
                }
                Err(Inner::Failed(e)) => last_error = Some(e),
            }
        }
        checkpoints.set_restart(None);
        let Some(state) = best else {
            if stopped {
                return Err(Inner::Halt);
            }
            return Err(Inner::Failed(last_error.unwrap_or(
                ClusterError::NumericalError("no valid mixture restart"),
            )));
        };
        Ok(GaussianMixtureModel {
            state,
            stopped_early: stopped,
        })
    }
    /// Fit the mixture to `data` and return the most likely component of each
    /// training sample: [`fit`](Self::fit) followed by
    /// [`GaussianMixtureModel::predict`] on the same rows.
    ///
    /// scikit-learn 1.9.1's `GaussianMixture.fit_predict` ends with a final
    /// E step for the same reason, so that its labels always equal
    /// `fit(X).predict(X)`. The mixture model stores no training labels, so
    /// this is a prediction from the fitted parameters, not a by-product of
    /// the fit.
    pub fn fit_predict(&self, data: ArrayView2<'_, f64>) -> Result<Array1<i32>, ClusterError> {
        self.fit(data)?.predict(data)
    }
    fn validated_init(&self, d: usize) -> Result<Init, ClusterError> {
        let k = self.n_components;
        let mut init = Init::default();
        if let Some(w) = &self.weights_init {
            if w.len() != k {
                return Err(ClusterError::InvalidParameter(
                    "weights_init must have shape (n_components,)",
                ));
            }
            if w.iter().any(|v| !v.is_finite() || *v < 0. || *v > 1.) {
                return Err(ClusterError::InvalidParameter(
                    "weights_init entries must be finite and in [0, 1]",
                ));
            }
            if (1. - w.sum()).abs() > WEIGHTS_SUM_TOLERANCE {
                return Err(ClusterError::InvalidParameter(
                    "weights_init must sum to 1 within 1e-8",
                ));
            }
            init.weights = Some(w.clone());
        }
        if let Some(m) = &self.means_init {
            if m.dim() != (k, d) {
                return Err(ClusterError::InvalidParameter(
                    "means_init must have shape (n_components, n_features)",
                ));
            }
            if m.iter().any(|v| !v.is_finite()) {
                return Err(ClusterError::InvalidParameter("means_init must be finite"));
            }
            init.means = Some(m.clone());
        }
        if let Some(p) = &self.precisions_init {
            init.covariances = Some(precisions_to_covariances(p, self.covariance_type, k, d)?);
        }
        Ok(init)
    }
    /// One restart: its initial parameters, then EM.
    fn fit_once<O: Observe>(
        &self,
        data: ArrayView2<'_, f64>,
        seed: u64,
        given: &Init,
        checkpoints: &mut Checkpoints<O>,
    ) -> Result<Run, Inner<ClusterError>> {
        let state = self.initial_state(data, seed, given, checkpoints)?;
        self.em(data, state, checkpoints)
    }
    /// A restart's starting parameters: the given ones, with any missing
    /// estimated from the k-means responsibilities for `seed`.
    fn initial_state<O: Observe>(
        &self,
        data: ArrayView2<'_, f64>,
        seed: u64,
        given: &Init,
        checkpoints: &mut Checkpoints<O>,
    ) -> Result<State, Inner<ClusterError>> {
        let state = if let (Some(weights), Some(means), Some(covariances)) =
            (&given.weights, &given.means, &given.covariances)
        {
            State {
                weights: weights.clone(),
                means: means.clone(),
                covariances: covariances.clone(),
                converged: false,
                n_iter: 0,
                lower_bound: f64::NEG_INFINITY,
            }
        } else {
            // Nested: a stop inside passes up as a stop, never as a model.
            let init = KMeans::new()
                .n_clusters(self.n_components)
                .n_init(1)
                .random_state(seed)
                .fit_observed(data, checkpoints, Role::Nested)?;
            let mut resp = Array2::zeros((data.nrows(), self.n_components));
            for (i, &label) in init.labels().iter().enumerate() {
                resp[[
                    i,
                    usize::try_from(label).expect("k-means labels are nonnegative"),
                ]] = 1.;
            }
            let mut state = maximize(data, &resp, self.covariance_type, self.reg_covar)?;
            if let Some(w) = &given.weights {
                state.weights = w.clone();
            }
            if let Some(m) = &given.means {
                state.means = m.clone();
            }
            if let Some(c) = &given.covariances {
                state.covariances = c.clone();
            }
            state
        };
        Ok(state)
    }
    /// EM iterations from `state` until the stopping rule, then the final
    /// likelihood.
    fn em<O: Observe>(
        &self,
        data: ArrayView2<'_, f64>,
        mut state: State,
        checkpoints: &mut Checkpoints<O>,
    ) -> Result<Run, Inner<ClusterError>> {
        // scikit-learn 1.9.1 `BaseMixture.fit_predict`: each iteration takes
        // the E step of the current parameters (their mean log likelihood),
        // then the M step, then tests the change in that likelihood. So it
        // stops one M step after the likelihood first changes by less than
        // `tol`, and that M step's parameters are returned.
        let mut previous = f64::NEG_INFINITY;
        let mut converged = false;
        let mut iterations = 0;
        let mut stopped = false;
        // A stop at the entry leaves this restart without a candidate.
        checkpoints
            .enter(Phase::Optimization, Total::AtMost(self.max_iter))
            .map_err(|Halt| Inner::Halt)?;
        for iteration in 1..=self.max_iter {
            let (responsibilities, scores) = expectation(data, &state)?;
            let lower = mean_score(&scores)?;
            state = maximize(
                data,
                &responsibilities,
                self.covariance_type,
                self.reg_covar,
            )?;
            iterations = iteration;
            // The convergence test comes before the checkpoint, so a stop on
            // the converging iteration keeps `converged`.
            converged = (lower - previous).abs() < self.tol;
            if checkpoints.step_with(Some(lower)).is_err() {
                stopped = true;
                break;
            }
            if converged {
                break;
            }
            previous = lower;
        }
        // The bound of the returned parameters, one E step past the one
        // scikit-learn reports as `lower_bound_`.
        let bound = expectation(data, &state).and_then(|(_, scores)| mean_score(&scores));
        let finalized = bound.map(|bound| {
            state.lower_bound = bound;
            state.n_iter = iterations;
            state.converged = converged;
            state
        });
        if stopped {
            return Ok(Run::Stopped(finalized));
        }
        Ok(Run::Finished(finalized?))
    }
}

impl GaussianMixtureModel {
    /// Whether an observer stopped the fit (see [`GaussianMixture::fit_with`]).
    /// The model is then the best valid restart so far;
    /// [`n_iter`](Self::n_iter) and [`converged`](Self::converged) describe it.
    pub fn stopped_early(&self) -> bool {
        self.stopped_early
    }
    /// Component weights, summing to one.
    pub fn weights(&self) -> &Array1<f64> {
        &self.state.weights
    }
    /// Component means, shape `(components, features)`.
    pub fn means(&self) -> &Array2<f64> {
        &self.state.means
    }
    /// Covariance estimates, including diagonal regularization.
    pub fn covariances(&self) -> &Covariances {
        &self.state.covariances
    }
    /// Whether the winning restart met the convergence tolerance.
    pub fn converged(&self) -> bool {
        self.state.converged
    }
    /// EM iterations in the winning restart.
    pub fn n_iter(&self) -> usize {
        self.state.n_iter
    }
    /// Final mean training log likelihood.
    pub fn lower_bound(&self) -> f64 {
        self.state.lower_bound
    }
    /// Posterior probabilities for new observations.
    pub fn predict_proba(&self, data: ArrayView2<'_, f64>) -> Result<Array2<f64>, ClusterError> {
        let state = &self.state;
        validate_predict(data, state.means.ncols())?;
        Ok(expectation(data, state)?.0)
    }
    /// Most likely component for each observation; ties choose the first.
    pub fn predict(&self, data: ArrayView2<'_, f64>) -> Result<Array1<i32>, ClusterError> {
        let p = self.predict_proba(data)?;
        Ok(Array1::from_iter(p.rows().into_iter().map(|row| {
            let mut best = 0;
            for j in 1..row.len() {
                if row[j] > row[best] {
                    best = j;
                }
            }
            i32::try_from(best).expect("component count fits i32")
        })))
    }
    /// Log mixture density for each observation.
    pub fn score_samples(&self, data: ArrayView2<'_, f64>) -> Result<Array1<f64>, ClusterError> {
        let state = &self.state;
        validate_predict(data, state.means.ncols())?;
        Ok(expectation(data, state)?.1)
    }
    fn parameters(&self) -> f64 {
        let s = &self.state;
        let k = s.means.nrows() as f64;
        let d = s.means.ncols() as f64;
        k * d + k - 1.
            + match s.covariances {
                Covariances::Full(_) => k * d * (d + 1.) / 2.,
                Covariances::Tied(_) => d * (d + 1.) / 2.,
                Covariances::Diag(_) => k * d,
                Covariances::Spherical(_) => k,
            }
    }
    /// Akaike information criterion on nonempty observations (smaller is better).
    pub fn aic(&self, data: ArrayView2<'_, f64>) -> Result<f64, ClusterError> {
        let p = self.parameters();
        validate_data(data)?;
        finite(-2. * self.score_samples(data)?.sum() + 2. * p)
    }
    /// Bayesian information criterion on nonempty observations (smaller is better).
    pub fn bic(&self, data: ArrayView2<'_, f64>) -> Result<f64, ClusterError> {
        let p = self.parameters();
        validate_data(data)?;
        finite(-2. * self.score_samples(data)?.sum() + (data.nrows() as f64).ln() * p)
    }
}
fn precisions_to_covariances(
    p: &Precisions,
    kind: CovarianceType,
    k: usize,
    d: usize,
) -> Result<Covariances, ClusterError> {
    let positive_inverse = |v: f64| -> Result<f64, ClusterError> {
        let inv = 1. / v;
        if v.is_finite() && v > 0. && inv.is_finite() {
            Ok(inv)
        } else {
            Err(ClusterError::InvalidParameter(
                "precisions_init entries must be positive with a finite inverse",
            ))
        }
    };
    match (p, kind) {
        (Precisions::Full(m), CovarianceType::Full) => {
            if m.dim() != (k, d, d) {
                return Err(ClusterError::InvalidParameter(
                    "full precisions_init must have shape (n_components, n_features, n_features)",
                ));
            }
            if m.iter().any(|v| !v.is_finite()) {
                return Err(ClusterError::InvalidParameter(
                    "precisions_init must be finite",
                ));
            }
            let mut out = Array3::zeros((k, d, d));
            for c in 0..k {
                let inv = invert_precision(m.index_axis(ndarray::Axis(0), c))?;
                out.index_axis_mut(ndarray::Axis(0), c).assign(&inv);
            }
            Ok(Covariances::Full(out))
        }
        (Precisions::Tied(m), CovarianceType::Tied) => {
            if m.dim() != (d, d) {
                return Err(ClusterError::InvalidParameter(
                    "tied precisions_init must have shape (n_features, n_features)",
                ));
            }
            if m.iter().any(|v| !v.is_finite()) {
                return Err(ClusterError::InvalidParameter(
                    "precisions_init must be finite",
                ));
            }
            Ok(Covariances::Tied(invert_precision(m.view())?))
        }
        (Precisions::Diag(m), CovarianceType::Diag) => {
            if m.dim() != (k, d) {
                return Err(ClusterError::InvalidParameter(
                    "diag precisions_init must have shape (n_components, n_features)",
                ));
            }
            let mut out = Array2::zeros((k, d));
            for (o, &v) in out.iter_mut().zip(m.iter()) {
                *o = positive_inverse(v)?;
            }
            Ok(Covariances::Diag(out))
        }
        (Precisions::Spherical(m), CovarianceType::Spherical) => {
            if m.len() != k {
                return Err(ClusterError::InvalidParameter(
                    "spherical precisions_init must have shape (n_components,)",
                ));
            }
            let mut out = Array1::zeros(k);
            for (o, &v) in out.iter_mut().zip(m.iter()) {
                *o = positive_inverse(v)?;
            }
            Ok(Covariances::Spherical(out))
        }
        _ => Err(ClusterError::InvalidParameter(
            "precisions_init layout must match covariance_type",
        )),
    }
}
/// Invert a symmetric positive-definite precision matrix to a covariance.
fn invert_precision(p: ArrayView2<'_, f64>) -> Result<Array2<f64>, ClusterError> {
    let d = p.nrows();
    for a in 0..d {
        for b in 0..a {
            let (x, y) = (p[[a, b]], p[[b, a]]);
            if (x - y).abs() > 1e-8 + 1e-5 * y.abs() {
                return Err(ClusterError::InvalidParameter(
                    "precisions_init matrices must be symmetric",
                ));
            }
        }
    }
    let invalid = || {
        ClusterError::InvalidParameter(
            "precisions_init matrices must be positive definite with a representable inverse",
        )
    };
    let lower = cholesky(p).map_err(|_| invalid())?.lower;
    // P = L L^T, so P^-1 = L^-T L^-1 with L^-1 lower triangular.
    let mut inv = Array2::<f64>::zeros((d, d));
    for j in 0..d {
        inv[[j, j]] = 1. / lower[[j, j]];
        for i in j + 1..d {
            let mut v = 0.;
            for q in j..i {
                v += lower[[i, q]] * inv[[q, j]];
            }
            inv[[i, j]] = -v / lower[[i, i]];
        }
    }
    let mut cov = Array2::<f64>::zeros((d, d));
    for a in 0..d {
        for b in 0..=a {
            let mut v = 0.;
            for q in a..d {
                v += inv[[q, a]] * inv[[q, b]];
            }
            cov[[a, b]] = v;
            cov[[b, a]] = v;
        }
    }
    if cov.iter().any(|v| !v.is_finite()) {
        return Err(invalid());
    }
    Ok(cov)
}
fn finite(x: f64) -> Result<f64, ClusterError> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(ClusterError::NumericalOverflow)
    }
}
fn mean_score(scores: &Array1<f64>) -> Result<f64, ClusterError> {
    finite(scores.iter().map(|v| v / scores.len() as f64).sum())
}

fn maximize(
    data: ArrayView2<'_, f64>,
    resp: &Array2<f64>,
    kind: CovarianceType,
    reg: f64,
) -> Result<State, ClusterError> {
    let (n, d) = data.dim();
    let k = resp.ncols();
    let mut counts = resp.sum_axis(ndarray::Axis(0));
    // An empty component retains tiny positive mass; centered means avoid
    // catastrophic E[x*x]-E[x]^2 cancellation on translated data.
    counts.mapv_inplace(|v| if v == 0. { 10. * f64::EPSILON } else { v });
    let total = counts.sum();
    let weights = counts.mapv(|v| v / total);
    let mut means = Array2::zeros((k, d));
    for c in 0..k {
        let anchor_index = (0..n)
            .max_by(|&a, &b| resp[[a, c]].total_cmp(&resp[[b, c]]))
            .expect("fit validated n >= 1");
        for j in 0..d {
            let anchor = data[[anchor_index, j]];
            let mut delta = 0.;
            for i in 0..n {
                if resp[[i, c]] > 0. {
                    delta += resp[[i, c]] / counts[c] * finite(data[[i, j]] - anchor)?;
                }
            }
            means[[c, j]] = finite(anchor + delta)?;
        }
    }
    let mut diag = Array2::zeros((k, d));
    let mut full = if matches!(kind, CovarianceType::Full | CovarianceType::Tied) {
        Some(Array3::zeros((k, d, d)))
    } else {
        None
    };
    for c in 0..k {
        for i in 0..n {
            let w = resp[[i, c]] / counts[c];
            if w == 0. {
                continue;
            }
            for a in 0..d {
                let da = finite(data[[i, a]] - means[[c, a]])?;
                // Multiplying by sqrt(weight) first avoids an unnecessary
                // overflow when a large residual has very small responsibility.
                let wa = da * w.sqrt();
                diag[[c, a]] += finite(wa * wa)?;
                if let Some(m) = &mut full {
                    for b in 0..=a {
                        let db = finite(data[[i, b]] - means[[c, b]])?;
                        m[[c, a, b]] += finite(wa * (db * w.sqrt()))?;
                    }
                }
            }
        }
    }
    let covariances = match kind {
        CovarianceType::Full => {
            let mut m = full.expect("full sums accumulated for full covariance");
            for c in 0..k {
                for a in 0..d {
                    for b in 0..=a {
                        m[[c, a, b]] = finite(m[[c, a, b]] + if a == b { reg } else { 0. })?;
                        m[[c, b, a]] = m[[c, a, b]];
                    }
                }
            }
            Covariances::Full(m)
        }
        CovarianceType::Tied => {
            let m = full.expect("full sums accumulated for tied covariance");
            let mut shared = Array2::zeros((d, d));
            for a in 0..d {
                for b in 0..=a {
                    let mut v = 0.;
                    for c in 0..k {
                        v += weights[c] * m[[c, a, b]];
                    }
                    shared[[a, b]] = finite(v + if a == b { reg } else { 0. })?;
                    shared[[b, a]] = shared[[a, b]];
                }
            }
            Covariances::Tied(shared)
        }
        CovarianceType::Diag => {
            for v in &mut diag {
                *v = finite(*v + reg)?;
            }
            Covariances::Diag(diag)
        }
        CovarianceType::Spherical => {
            let mut v = Array1::zeros(k);
            for c in 0..k {
                v[c] = finite(diag.row(c).iter().map(|v| v / d as f64).sum::<f64>() + reg)?;
            }
            Covariances::Spherical(v)
        }
    };
    Ok(State {
        weights,
        means,
        covariances,
        converged: false,
        n_iter: 0,
        lower_bound: f64::NEG_INFINITY,
    })
}

struct Factor {
    lower: Array2<f64>,
    logdet: f64,
}
fn cholesky(matrix: ArrayView2<'_, f64>) -> Result<Factor, ClusterError> {
    let d = matrix.nrows();
    let mut lower = Array2::<f64>::zeros((d, d));
    let mut logdet = 0.;
    for i in 0..d {
        for j in 0..=i {
            let mut v = matrix[[i, j]];
            for q in 0..j {
                v -= lower[[i, q]] * lower[[j, q]];
            }
            if i == j {
                if !v.is_finite() || v <= 0. {
                    return Err(ClusterError::NumericalError(
                        "covariance is not positive definite; increase reg_covar",
                    ));
                }
                lower[[i, j]] = v.sqrt();
                logdet += v.ln();
            } else {
                lower[[i, j]] = finite(v / lower[[j, j]])?;
            }
        }
    }
    Ok(Factor {
        lower,
        logdet: finite(logdet)?,
    })
}
fn expectation(
    data: ArrayView2<'_, f64>,
    s: &State,
) -> Result<(Array2<f64>, Array1<f64>), ClusterError> {
    let k = s.means.nrows();
    let d = s.means.ncols();
    let factors = match &s.covariances {
        Covariances::Full(m) => (0..k)
            .map(|c| cholesky(m.index_axis(ndarray::Axis(0), c)))
            .collect::<Result<Vec<_>, _>>()?,
        Covariances::Tied(m) => vec![cholesky(m.view())?],
        _ => vec![],
    };
    let mut logs = Array2::zeros((data.nrows(), k));
    let mut scores = Array1::zeros(data.nrows());
    let mut solved = vec![0.; d];
    for (i, row) in data.rows().into_iter().enumerate() {
        for c in 0..k {
            let mut squared = 0.;
            let mut logdet = 0.;
            match &s.covariances {
                Covariances::Full(_) | Covariances::Tied(_) => {
                    let factor = &factors[if factors.len() == 1 { 0 } else { c }];
                    logdet = factor.logdet;
                    for a in 0..d {
                        let mut delta = row[a] - s.means[[c, a]];
                        for (b, &value) in solved.iter().enumerate().take(a) {
                            delta -= factor.lower[[a, b]] * value;
                        }
                        solved[a] = delta / factor.lower[[a, a]];
                        if solved[a].is_nan() {
                            return Err(ClusterError::NumericalError("invalid covariance solve"));
                        }
                        if solved[a].is_infinite() {
                            squared = f64::INFINITY;
                            break;
                        }
                        squared += solved[a] * solved[a];
                    }
                }
                Covariances::Diag(v) => {
                    for a in 0..d {
                        let variance = v[[c, a]];
                        if variance <= 0. {
                            return Err(ClusterError::NumericalError(
                                "zero variance; increase reg_covar",
                            ));
                        }
                        let residual = (row[a] - s.means[[c, a]]) / variance.sqrt();
                        squared += residual * residual;
                        logdet += variance.ln();
                    }
                }
                Covariances::Spherical(v) => {
                    let variance = v[c];
                    if variance <= 0. {
                        return Err(ClusterError::NumericalError(
                            "zero variance; increase reg_covar",
                        ));
                    }
                    for a in 0..d {
                        let residual = (row[a] - s.means[[c, a]]) / variance.sqrt();
                        squared += residual * residual;
                    }
                    logdet = d as f64 * variance.ln();
                }
            }
            // An unrepresentably small component density is zero, provided
            // another component gives this observation finite mixture density.
            logs[[i, c]] = s.weights[c].ln()
                - 0.5 * (d as f64 * (2. * std::f64::consts::PI).ln() + logdet + squared);
            if logs[[i, c]].is_nan() || logs[[i, c]] == f64::INFINITY {
                return Err(ClusterError::NumericalError("invalid component density"));
            }
        }
        let max = logs
            .row(i)
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        finite(max)?;
        let sum = logs.row(i).iter().map(|v| (v - max).exp()).sum::<f64>();
        scores[i] = finite(max + sum.ln())?;
        for c in 0..k {
            logs[[i, c]] = (logs[[i, c]] - max).exp() / sum;
        }
    }
    Ok((logs, scores))
}

#[cfg(test)]
mod step_tests {
    use super::*;
    use ndarray::array;

    fn close<'a>(
        actual: impl IntoIterator<Item = &'a f64>,
        expected: impl IntoIterator<Item = f64>,
    ) {
        let actual: Vec<f64> = actual.into_iter().copied().collect();
        let expected: Vec<f64> = expected.into_iter().collect();
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(&expected) {
            assert!((a - e).abs() < 1e-12, "{actual:?} against {expected:?}");
        }
    }

    /// Hard responsibilities: component 0 holds (0,0) and (2,4), component 1
    /// holds (10,0) and (14,0). `reg` is added to every variance.
    #[test]
    fn m_step_gives_weighted_moments_for_each_covariance_type() {
        let x = array![[0.0, 0.0], [2.0, 4.0], [10.0, 0.0], [14.0, 0.0]];
        let resp = array![[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]];
        let step = |kind| maximize(x.view(), &resp, kind, 0.5).unwrap();
        let full = step(CovarianceType::Full);
        close(&full.weights, [0.5, 0.5]);
        close(&full.means, [1.0, 2.0, 12.0, 0.0]);
        let Covariances::Full(c) = full.covariances else {
            panic!("full")
        };
        close(&c, [1.5, 2.0, 2.0, 4.5, 4.5, 0.0, 0.0, 0.5]);
        let Covariances::Tied(c) = step(CovarianceType::Tied).covariances else {
            panic!("tied")
        };
        close(&c, [3.0, 1.0, 1.0, 2.5]);
        let Covariances::Diag(c) = step(CovarianceType::Diag).covariances else {
            panic!("diag")
        };
        close(&c, [1.5, 4.5, 4.5, 0.5]);
        let Covariances::Spherical(c) = step(CovarianceType::Spherical).covariances else {
            panic!("spherical")
        };
        close(&c, [3.0, 2.5]);
    }

    #[test]
    fn m_step_weights_soft_responsibilities() {
        let x = array![[0.0], [4.0]];
        let resp = array![[0.75, 0.25], [0.25, 0.75]];
        let s = maximize(x.view(), &resp, CovarianceType::Diag, 0.0).unwrap();
        close(&s.weights, [0.5, 0.5]);
        close(&s.means, [1.0, 3.0]);
        let Covariances::Diag(c) = s.covariances else {
            panic!("diag")
        };
        close(&c, [3.0, 3.0]);
    }

    fn state(weights: Array1<f64>, means: Array2<f64>, covariances: Covariances) -> State {
        State {
            weights,
            means,
            covariances,
            converged: false,
            n_iter: 0,
            lower_bound: f64::NEG_INFINITY,
        }
    }

    #[test]
    fn e_step_gives_posteriors_and_log_densities() {
        let s = state(
            array![0.25, 0.75],
            array![[0.0], [4.0]],
            Covariances::Spherical(array![1.0, 4.0]),
        );
        let (resp, scores) = expectation(array![[1.0]].view(), &s).unwrap();
        let density = |w: f64, m: f64, v: f64| {
            w * (-0.5 * (1.0 - m) * (1.0 - m) / v).exp() / (2.0 * std::f64::consts::PI * v).sqrt()
        };
        let (a, b) = (density(0.25, 0.0, 1.0), density(0.75, 4.0, 4.0));
        close(&resp, [a / (a + b), b / (a + b)]);
        close(&scores, [(a + b).ln()]);
    }

    /// Covariance [[2,1],[1,2]]: determinant 3, and (1,0) has squared
    /// Mahalanobis distance 2/3.
    #[test]
    fn e_step_solves_a_correlated_covariance() {
        let c = array![[2.0, 1.0], [1.0, 2.0]];
        let want = -0.5 * (2.0 * (2.0 * std::f64::consts::PI).ln() + 3.0_f64.ln() + 2.0 / 3.0);
        for covariances in [
            Covariances::Full(c.clone().insert_axis(ndarray::Axis(0))),
            Covariances::Tied(c),
        ] {
            let s = state(array![1.0], array![[0.0, 0.0]], covariances);
            let (resp, scores) = expectation(array![[1.0, 0.0]].view(), &s).unwrap();
            close(&resp, [1.0]);
            close(&scores, [want]);
        }
    }

    #[test]
    fn e_step_gives_a_vanishing_component_no_responsibility() {
        let s = state(
            array![0.5, 0.5],
            array![[0.0], [1e200]],
            Covariances::Diag(array![[1.0], [1.0]]),
        );
        let (resp, scores) = expectation(array![[0.0]].view(), &s).unwrap();
        close(&resp, [1.0, 0.0]);
        close(
            &scores,
            [0.5_f64.ln() - 0.5 * (2.0 * std::f64::consts::PI).ln()],
        );
    }
}
