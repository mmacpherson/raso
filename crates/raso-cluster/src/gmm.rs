//! Gaussian mixture maximum-likelihood estimation by expectation maximization.
use crate::common::{validate_data, validate_predict};
use crate::{ClusterError, KMeans};
use ndarray::{Array1, Array2, Array3, ArrayView2};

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

#[derive(Clone)]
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
/// observations. Each restart uses a deterministic seed derived from
/// `random_state`; the highest final mean log likelihood wins.
///
/// `lower_bound()` is the mean log likelihood of the returned fitted model.
/// Exhausting `max_iter` returns the latest model with `converged() == false`.
/// Unrepresentable model parameters or mixture likelihoods return a numerical
/// error; individual vanishing component densities are allowed. Failed fits
/// retain any previous fitted model. Prediction always uses the fitted state,
/// even if builder options are subsequently changed.
pub struct GaussianMixture {
    n_components: usize,
    covariance_type: CovarianceType,
    reg_covar: f64,
    max_iter: usize,
    tol: f64,
    n_init: usize,
    random_state: u64,
    state: Option<State>,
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
            reg_covar: 1e-6,
            max_iter: 100,
            tol: 1e-3,
            n_init: 1,
            random_state: 0,
            state: None,
        }
    }
    /// Set the number of components.
    pub fn n_components(mut self, value: usize) -> Self {
        self.n_components = value;
        self
    }
    /// Set the covariance constraint.
    pub fn covariance_type(mut self, value: CovarianceType) -> Self {
        self.covariance_type = value;
        self
    }
    /// Set the nonnegative diagonal covariance regularization.
    pub fn reg_covar(mut self, value: f64) -> Self {
        self.reg_covar = value;
        self
    }
    /// Set the positive maximum EM iterations per restart.
    pub fn max_iter(mut self, value: usize) -> Self {
        self.max_iter = value;
        self
    }
    /// Set the nonnegative absolute mean log likelihood convergence tolerance.
    pub fn tol(mut self, value: f64) -> Self {
        self.tol = value;
        self
    }
    /// Set the positive number of deterministic restarts.
    pub fn n_init(mut self, value: usize) -> Self {
        self.n_init = value;
        self
    }
    /// Set the initialization seed.
    pub fn random_state(mut self, value: u64) -> Self {
        self.random_state = value;
        self
    }
    /// Fit the mixture, retaining the best restart.
    pub fn fit(&mut self, data: ArrayView2<'_, f64>) -> Result<&mut Self, ClusterError> {
        validate_data(data)?;
        if self.n_components == 0 || self.n_components > data.nrows() {
            return Err(ClusterError::InvalidParameter(
                "n_components must be in 1..=n_samples",
            ));
        }
        if self.n_init == 0
            || self.max_iter == 0
            || !self.tol.is_finite()
            || self.tol < 0.
            || !self.reg_covar.is_finite()
            || self.reg_covar < 0.
        {
            return Err(ClusterError::InvalidParameter(
                "n_init/max_iter must be positive; tol/reg_covar must be finite and nonnegative",
            ));
        }
        let mut best: Option<State> = None;
        let mut last_error = None;
        for restart in 0..self.n_init {
            match self.fit_once(
                data,
                self.random_state
                    .wrapping_add((restart as u64).wrapping_mul(0x9e3779b97f4a7c15)),
            ) {
                Ok(candidate) => {
                    if best
                        .as_ref()
                        .is_none_or(|b| candidate.lower_bound > b.lower_bound)
                    {
                        best = Some(candidate);
                    }
                }
                Err(e) => last_error = Some(e),
            }
        }
        self.state = Some(best.ok_or_else(|| {
            last_error.unwrap_or(ClusterError::NumericalError("no valid mixture restart"))
        })?);
        Ok(self)
    }
    fn fit_once(&self, data: ArrayView2<'_, f64>, seed: u64) -> Result<State, ClusterError> {
        let mut init = KMeans::new()
            .n_clusters(self.n_components)
            .n_init(1)
            .random_state(seed);
        init.fit(data)?;
        let mut resp = Array2::zeros((data.nrows(), self.n_components));
        for (i, &label) in init
            .labels()
            .ok_or(ClusterError::NotFitted)?
            .iter()
            .enumerate()
        {
            resp[[i, label as usize]] = 1.;
        }
        let mut state = maximize(data, &resp, self.covariance_type, self.reg_covar)?;
        let (mut responsibilities, initial) = expectation(data, &state)?;
        let mut previous = mean_score(&initial)?;
        for iteration in 1..=self.max_iter {
            state = maximize(
                data,
                &responsibilities,
                self.covariance_type,
                self.reg_covar,
            )?;
            let (next, scores) = expectation(data, &state)?;
            let lower = mean_score(&scores)?;
            state.n_iter = iteration;
            state.lower_bound = lower;
            if (lower - previous).abs() < self.tol {
                state.converged = true;
                break;
            }
            previous = lower;
            responsibilities = next;
        }
        Ok(state)
    }
    /// Component weights, summing to one.
    pub fn weights(&self) -> Option<&Array1<f64>> {
        self.state.as_ref().map(|s| &s.weights)
    }
    /// Component means, shape `(components, features)`.
    pub fn means(&self) -> Option<&Array2<f64>> {
        self.state.as_ref().map(|s| &s.means)
    }
    /// Covariance estimates, including diagonal regularization.
    pub fn covariances(&self) -> Option<&Covariances> {
        self.state.as_ref().map(|s| &s.covariances)
    }
    /// Whether the winning restart met the convergence tolerance.
    pub fn converged(&self) -> bool {
        self.state.as_ref().is_some_and(|s| s.converged)
    }
    /// EM iterations in the winning restart.
    pub fn n_iter(&self) -> Option<usize> {
        self.state.as_ref().map(|s| s.n_iter)
    }
    /// Final mean training log likelihood.
    pub fn lower_bound(&self) -> Option<f64> {
        self.state.as_ref().map(|s| s.lower_bound)
    }
    /// Posterior probabilities for new observations.
    pub fn predict_proba(&self, data: ArrayView2<'_, f64>) -> Result<Array2<f64>, ClusterError> {
        let state = self.state.as_ref().ok_or(ClusterError::NotFitted)?;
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
            best as i32
        })))
    }
    /// Log mixture density for each observation.
    pub fn score_samples(&self, data: ArrayView2<'_, f64>) -> Result<Array1<f64>, ClusterError> {
        let state = self.state.as_ref().ok_or(ClusterError::NotFitted)?;
        validate_predict(data, state.means.ncols())?;
        Ok(expectation(data, state)?.1)
    }
    fn parameters(&self) -> Result<f64, ClusterError> {
        let s = self.state.as_ref().ok_or(ClusterError::NotFitted)?;
        let k = s.means.nrows() as f64;
        let d = s.means.ncols() as f64;
        Ok(k * d + k - 1.
            + match s.covariances {
                Covariances::Full(_) => k * d * (d + 1.) / 2.,
                Covariances::Tied(_) => d * (d + 1.) / 2.,
                Covariances::Diag(_) => k * d,
                Covariances::Spherical(_) => k,
            })
    }
    /// Akaike information criterion on nonempty observations (smaller is better).
    pub fn aic(&self, data: ArrayView2<'_, f64>) -> Result<f64, ClusterError> {
        let p = self.parameters()?;
        validate_data(data)?;
        finite(-2. * self.score_samples(data)?.sum() + 2. * p)
    }
    /// Bayesian information criterion on nonempty observations (smaller is better).
    pub fn bic(&self, data: ArrayView2<'_, f64>) -> Result<f64, ClusterError> {
        let p = self.parameters()?;
        validate_data(data)?;
        finite(-2. * self.score_samples(data)?.sum() + (data.nrows() as f64).ln() * p)
    }
}
fn finite(x: f64) -> Result<f64, ClusterError> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(ClusterError::NumericalError(
            "Gaussian mixture arithmetic exceeded numerical range",
        ))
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
            .unwrap();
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
            let mut m = full.unwrap();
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
            let m = full.unwrap();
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
