use ndarray::{Array2, ArrayView2};
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;

use super::affinity::joint_probabilities_observed;
use super::distance::DistanceMetric;
use super::error::TsneError;
use crate::Progress;
use crate::progress::{Checkpoints, Inner, Observe, Phase, Silent, Total, Watch, halting, settle};
use std::ops::ControlFlow;

/// Exact t-SNE (van der Maaten & Hinton, 2008) in pure Rust.
///
/// Uses Gaussian perplexity-matched affinities, early exaggeration, momentum
/// switching, and adaptive per-coordinate gains.
///
/// # Differences from scikit-learn
///
/// Momentum (velocity) and the adaptive gains carry over from the
/// early-exaggeration phase into the main phase, as in van der Maaten's
/// reference implementations (`tsne.py`, `tsne_p.m`, `bhtsne`) and in
/// openTSNE 1.0.4. scikit-learn 1.9.1 resets both when exaggeration ends,
/// so raso's trajectory just after that phase differs from scikit-learn's;
/// final results agree with it within seed-to-seed variation.
///
/// # Reproducibility
///
/// Results are reproducible for the same data, parameters, seed, platform and
/// build, but not guaranteed bit-identical across platforms (for example
/// native Linux and WebAssembly give visibly different layouts of equal
/// quality); see "Reproducibility" in the README.
#[derive(Clone, Debug)]
pub struct Tsne {
    n_components: usize,
    perplexity: f64,
    learning_rate: f64,
    n_iter: usize,
    early_exaggeration: f64,
    early_exaggeration_iter: usize,
    metric: DistanceMetric,
    random_state: u64,
    initial_embedding: Option<Array2<f64>>,
}

/// A fitted t-SNE embedding, returned by [`Tsne::fit`]: the layout and its
/// final Kullback-Leibler divergence. t-SNE defines no out-of-sample
/// transform.
#[derive(Clone, Debug)]
pub struct TsneModel {
    embedding: Array2<f64>,
    kl_divergence: f64,
    n_iter: usize,
    stopped_early: bool,
}

impl TsneModel {
    /// The embedding, shape `(n_samples, n_components)`.
    pub fn embedding(&self) -> &Array2<f64> {
        &self.embedding
    }

    /// Kullback-Leibler divergence `KL(P || Q)` of the final embedding.
    pub fn kl_divergence(&self) -> f64 {
        self.kl_divergence
    }

    /// Gradient-descent iterations run: `n_iter`, or fewer if the fit was
    /// stopped early.
    pub fn n_iter(&self) -> usize {
        self.n_iter
    }

    /// Whether an observer stopped the fit (see [`Tsne::fit_with`]). The
    /// embedding is then the state after [`n_iter`](Self::n_iter) iterations,
    /// the same as a fit with that many iterations.
    pub fn stopped_early(&self) -> bool {
        self.stopped_early
    }

    /// The embedding, consuming the model.
    pub fn into_embedding(self) -> Array2<f64> {
        self.embedding
    }
}

impl Default for Tsne {
    fn default() -> Self {
        Self::new()
    }
}

impl Tsne {
    /// Create a t-SNE estimator with the default parameters.
    pub fn new() -> Self {
        Self {
            n_components: 2,
            perplexity: 30.0,
            learning_rate: 200.0,
            n_iter: 1000,
            early_exaggeration: 12.0,
            early_exaggeration_iter: 250,
            metric: DistanceMetric::default(),
            random_state: 0,
            initial_embedding: None,
        }
    }

    /// Dimension of the embedding (default 2). Must be at least 1.
    #[must_use]
    pub fn n_components(mut self, n: usize) -> Self {
        self.n_components = n;
        self
    }

    /// Target perplexity of each point's conditional distribution (default
    /// 30.0). Must be finite, positive and less than the number of samples.
    /// The distribution is over all other points, as in scikit-learn's exact
    /// method, so the same value means the same as there.
    #[must_use]
    pub fn perplexity(mut self, p: f64) -> Self {
        self.perplexity = p;
        self
    }

    /// Gradient descent learning rate (default 200.0). Must be finite and
    /// positive.
    #[must_use]
    pub fn learning_rate(mut self, lr: f64) -> Self {
        self.learning_rate = lr;
        self
    }

    /// Total number of gradient descent iterations, including the
    /// early-exaggeration phase (default 1000).
    #[must_use]
    pub fn n_iter(mut self, n: usize) -> Self {
        self.n_iter = n;
        self
    }

    /// Factor applied to the affinities during the early-exaggeration phase
    /// (default 12.0). Must be finite and at least 1.0.
    #[must_use]
    pub fn early_exaggeration(mut self, exag: f64) -> Self {
        self.early_exaggeration = exag;
        self
    }

    /// Length of the early-exaggeration phase in iterations (default 250, as
    /// in scikit-learn and openTSNE). During this phase affinities are
    /// multiplied by [`early_exaggeration`](Self::early_exaggeration) and the
    /// momentum is 0.5; afterwards exaggeration is 1 and momentum 0.8.
    ///
    /// If `n_iter` is at or below this length, every iteration is in the
    /// exaggeration phase and the result is the exaggerated layout.
    /// scikit-learn 1.9.1 behaves the same at `max_iter == 250` but rejects
    /// `max_iter < 250`; raso accepts any `n_iter`. Set 0 to disable early
    /// exaggeration. Before 0.4 the phase lasted `min(n_iter / 4, 250)`
    /// iterations; pass `n_iter / 4` to reproduce that schedule.
    #[must_use]
    pub fn early_exaggeration_iter(mut self, n: usize) -> Self {
        self.early_exaggeration_iter = n;
        self
    }

    /// Distance metric (default Euclidean). Under cosine distance a zero
    /// vector is at distance 1 from any nonzero vector and 0 from another
    /// zero vector; see [`DistanceMetric`].
    #[must_use]
    pub fn metric(mut self, m: DistanceMetric) -> Self {
        self.metric = m;
        self
    }

    /// Start the optimisation from `init` (shape `n_samples x n_components`)
    /// instead of the default random Gaussian start (standard deviation
    /// 1e-4). The array is used as given, without rescaling, as scikit-learn
    /// does for an array `init`; with it set, `random_state` has no effect.
    /// Shape and finiteness are checked by [`fit`](Self::fit), which also
    /// returns [`TsneError::NumericalOverflow`] if squared distances between
    /// its rows overflow `f64` (coordinates beyond about `1e154`).
    #[must_use]
    pub fn initial_embedding(mut self, init: Array2<f64>) -> Self {
        self.initial_embedding = Some(init);
        self
    }

    /// Seed for the random initial embedding (default 0, so results are
    /// deterministic either way). Unused when
    /// [`initial_embedding`](Self::initial_embedding) is set.
    #[must_use]
    pub fn random_state(mut self, seed: u64) -> Self {
        self.random_state = seed;
        self
    }

    fn validate(&self, data: ArrayView2<'_, f64>) -> Result<(), TsneError> {
        let (n_samples, n_features) = data.dim();
        if n_samples == 0 {
            return Err(TsneError::EmptyInput);
        }
        if n_features == 0 {
            return Err(TsneError::ZeroFeatures);
        }
        if self.n_components == 0 {
            return Err(TsneError::InvalidComponents(0));
        }
        if !self.perplexity.is_finite() || self.perplexity <= 0.0 {
            return Err(TsneError::InvalidPerplexity(self.perplexity));
        }
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 {
            return Err(TsneError::InvalidLearningRate(self.learning_rate));
        }
        if !self.early_exaggeration.is_finite() || self.early_exaggeration < 1.0 {
            return Err(TsneError::InvalidEarlyExaggeration(self.early_exaggeration));
        }
        if self.perplexity >= n_samples as f64 {
            return Err(TsneError::PerplexityTooLarge {
                perplexity: self.perplexity,
                n_samples,
            });
        }
        if !data.iter().all(|v| v.is_finite()) {
            return Err(TsneError::NonFiniteInput);
        }
        if let Some(init) = &self.initial_embedding {
            let expected = [n_samples, self.n_components];
            let got = [init.nrows(), init.ncols()];
            if got != expected {
                return Err(TsneError::InvalidInitialEmbedding { expected, got });
            }
            if !init.iter().all(|v| v.is_finite()) {
                return Err(TsneError::NonFiniteInitialEmbedding);
            }
        }
        Ok(())
    }

    /// Fit t-SNE: affinities, then gradient descent from the start layout.
    pub fn fit(&self, data: ArrayView2<'_, f64>) -> Result<TsneModel, TsneError> {
        settle(self.fit_observed(data, &mut Checkpoints::new(Silent)))
    }

    /// [`fit`](Self::fit), calling `observer` with [`Progress`] at each
    /// checkpoint: `Neighbors` and `Affinities` segments in blocks of rows,
    /// then one `Optimization` segment of `n_iter` iterations.
    ///
    /// If the observer returns `ControlFlow::Break(())` before the first
    /// iteration completes, the fit returns [`TsneError::Interrupted`]. After
    /// that, it returns the model at the last completed iteration, with the
    /// final KL divergence computed for it and
    /// [`stopped_early`](TsneModel::stopped_early) true; computing that
    /// divergence may still fail with its ordinary error. With an observer
    /// that always continues, the result is bit-identical to `fit`.
    ///
    /// [`Progress`]: crate::Progress
    pub fn fit_with<F>(
        &self,
        data: ArrayView2<'_, f64>,
        observer: F,
    ) -> Result<TsneModel, TsneError>
    where
        F: FnMut(&Progress) -> ControlFlow<()>,
    {
        settle(self.fit_observed(data, &mut Checkpoints::new(Watch(observer))))
    }

    /// Fit t-SNE and return the low-dimensional embedding: [`fit`](Self::fit)
    /// followed by [`TsneModel::into_embedding`].
    pub fn fit_transform(&self, data: ArrayView2<'_, f64>) -> Result<Array2<f64>, TsneError> {
        Ok(self.fit(data)?.into_embedding())
    }

    /// [`fit_transform`](Self::fit_transform) with an observer, as
    /// [`fit_with`](Self::fit_with). The model is discarded, and with it
    /// [`stopped_early`](TsneModel::stopped_early); use `fit_with` to read it.
    pub fn fit_transform_with<F>(
        &self,
        data: ArrayView2<'_, f64>,
        observer: F,
    ) -> Result<Array2<f64>, TsneError>
    where
        F: FnMut(&Progress) -> ControlFlow<()>,
    {
        Ok(self.fit_with(data, observer)?.into_embedding())
    }

    fn fit_observed<O: Observe>(
        &self,
        data: ArrayView2<'_, f64>,
        checkpoints: &mut Checkpoints<O>,
    ) -> Result<TsneModel, Inner<TsneError>> {
        let (p, y) = self.prepare(data, checkpoints)?;
        self.optimize(&p, y, checkpoints)
    }

    /// Validate, compute the joint probabilities `P` and build the start
    /// layout: everything before gradient descent.
    fn prepare<O: Observe>(
        &self,
        data: ArrayView2<'_, f64>,
        checkpoints: &mut Checkpoints<O>,
    ) -> Result<(Array2<f64>, Array2<f64>), Inner<TsneError>> {
        self.validate(data)?;

        let n = data.nrows();
        let d = self.n_components;
        let p = halting(joint_probabilities_observed(
            data,
            self.perplexity,
            self.metric,
            checkpoints,
        ))?;

        let y = match &self.initial_embedding {
            Some(init) => init.clone(),
            None => {
                let mut rng = ChaCha8Rng::seed_from_u64(self.random_state);
                let mut y = Array2::zeros((n, d));
                for i in 0..n {
                    for k in 0..d {
                        let u1: f64 = rng.random::<f64>().max(1e-12);
                        let u2: f64 = rng.random::<f64>();
                        let g = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
                        y[[i, k]] = g * 1e-4;
                    }
                }
                y
            }
        };
        Ok((p, y))
    }

    /// Gradient descent with early exaggeration from the start layout `y`,
    /// then the final KL divergence.
    fn optimize<O: Observe>(
        &self,
        p: &Array2<f64>,
        y: Array2<f64>,
        checkpoints: &mut Checkpoints<O>,
    ) -> Result<TsneModel, Inner<TsneError>> {
        let (n, d) = y.dim();
        let mut state = Descent {
            y,
            velocity: Array2::<f64>::zeros((n, d)),
            gains: Array2::from_elem((n, d), 1.0_f64),
            grad: Array2::zeros((n, d)),
            q_num: Array2::zeros((n, n)),
        };

        let exag_stop = self.early_exaggeration_iter.min(self.n_iter);

        // Velocity and gains deliberately carry across the end of early
        // exaggeration (exag_stop), as in van der Maaten's tsne.py, tsne_p.m
        // and bhtsne and in openTSNE 1.0.4 (one optimizer object kept across
        // its two optimize calls). scikit-learn 1.9.1 resets both there, as a
        // side effect of calling _gradient_descent once per phase. Measured on
        // three small datasets (blobs, s_curve, nested; n_iter 1000): no
        // significant difference at 10 seeds; at 50 seeds the reset gave
        // slightly lower final KL on two of the three. Kept as is by decision.
        halting(checkpoints.enter(Phase::Optimization, Total::Exact(self.n_iter)))?;
        let mut completed = 0;
        let mut stopped_early = false;
        for iter in 0..self.n_iter {
            let exag = if iter < exag_stop {
                self.early_exaggeration
            } else {
                1.0
            };
            let momentum = if iter < exag_stop { 0.5 } else { 0.8 };
            gradient_step(p, &mut state, exag, momentum, self.learning_rate)?;
            completed = iter + 1;
            // A stop here keeps this iteration's layout: a valid model.
            if checkpoints.step().is_err() {
                stopped_early = true;
                break;
            }
        }

        // Compute final KL(P || Q)
        let Descent { y, mut q_num, .. } = state;
        let inv_sum_q = 1.0 / student_t(&y, &mut q_num)?;
        let mut kl = 0.0;
        for i in 0..n {
            for j in 0..n {
                if i != j && p[[i, j]] > 1e-12 {
                    let q_ij = (q_num[[i, j]] * inv_sum_q).max(1e-12);
                    kl += p[[i, j]] * (p[[i, j]] / q_ij).ln();
                }
            }
        }
        if !kl.is_finite() {
            return Err(Inner::Failed(TsneError::NumericalOverflow));
        }

        Ok(TsneModel {
            embedding: y,
            kl_divergence: kl.max(0.0),
            n_iter: completed,
            stopped_early,
        })
    }
}

/// Gradient-descent state carried from one iteration to the next.
#[derive(Debug)]
struct Descent {
    /// Current layout, `(n_samples, n_components)`.
    y: Array2<f64>,
    velocity: Array2<f64>,
    gains: Array2<f64>,
    /// Scratch for the gradient.
    grad: Array2<f64>,
    /// Scratch for the Student-t numerators, `(n_samples, n_samples)`.
    q_num: Array2<f64>,
}

/// One gradient-descent iteration: Student-t affinities of the current
/// layout, the KL gradient with affinities `P` multiplied by `exag`, the
/// adaptive-gain momentum update, and re-centring.
fn gradient_step(
    p: &Array2<f64>,
    state: &mut Descent,
    exag: f64,
    momentum: f64,
    learning_rate: f64,
) -> Result<(), TsneError> {
    let Descent {
        y,
        velocity,
        gains,
        grad,
        q_num,
    } = state;
    let (n, d) = y.dim();
    let min_gain = 0.01_f64;

    let inv_sum_q = 1.0 / student_t(y, q_num)?;

    // Gradient: dC/dy_i = 4 * sum_j (exag * P_ij - Q_ij) * (y_i - y_j) * q_num[i, j]
    grad.fill(0.0);
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let q_ij = (q_num[[i, j]] * inv_sum_q).max(1e-12);
            let mult = 4.0 * (exag * p[[i, j]] - q_ij) * q_num[[i, j]];
            for k in 0..d {
                grad[[i, k]] += mult * (y[[i, k]] - y[[j, k]]);
            }
        }
    }

    // Adaptive gains + momentum update. The gain rule is tsne.py's
    // (grow by 0.2 when gradient and velocity signs differ, else shrink
    // by 0.8, floor 0.01). Implementations differ only when the
    // previous update is exactly zero: scikit-learn always shrinks,
    // bhtsne/tsne_p.m/openTSNE grow for any nonzero gradient, and
    // tsne.py (and raso) grow if the gradient is positive.
    for i in 0..n {
        for k in 0..d {
            let g = grad[[i, k]];
            let v = velocity[[i, k]];
            let same_sign = (g > 0.0) == (v > 0.0);
            let next_gain = if same_sign {
                (gains[[i, k]] * 0.8).max(min_gain)
            } else {
                gains[[i, k]] + 0.2
            };
            gains[[i, k]] = next_gain;
            let next_v = momentum * v - learning_rate * next_gain * g;
            velocity[[i, k]] = next_v;
            y[[i, k]] += next_v;
        }
    }

    // Re-center embedding around zero mean
    for k in 0..d {
        let mean = (0..n).map(|i| y[[i, k]]).sum::<f64>() / n as f64;
        if !mean.is_finite() {
            return Err(TsneError::NumericalOverflow);
        }
        for i in 0..n {
            y[[i, k]] -= mean;
            if !y[[i, k]].is_finite() {
                return Err(TsneError::NumericalOverflow);
            }
        }
    }
    Ok(())
}

/// Student-t affinities `q_num[i, j] = 1 / (1 + |y_i - y_j|^2)` (zero
/// diagonal); returns their sum, the normalizer of Q.
///
/// A squared embedding distance that overflows would make its weight exactly
/// zero and, once every distance overflows, leave Q without a normalizer
/// while a floored KL still looks finite. That is reported as
/// [`TsneError::NumericalOverflow`], for a supplied initial embedding as for
/// a diverged optimization; a supplied start is never rescaled.
fn student_t(y: &Array2<f64>, q_num: &mut Array2<f64>) -> Result<f64, TsneError> {
    let (n, d) = y.dim();
    let mut sum_q = 0.0;
    for i in 0..n {
        q_num[[i, i]] = 0.0;
        for j in (i + 1)..n {
            let mut dist_sq = 0.0;
            for k in 0..d {
                let diff = y[[i, k]] - y[[j, k]];
                dist_sq += diff * diff;
            }
            if !dist_sq.is_finite() {
                return Err(TsneError::NumericalOverflow);
            }
            let inv = 1.0 / (1.0 + dist_sq);
            q_num[[i, j]] = inv;
            q_num[[j, i]] = inv;
            sum_q += 2.0 * inv;
        }
    }
    if sum_q > 0.0 && sum_q.is_finite() {
        Ok(sum_q)
    } else {
        Err(TsneError::NumericalOverflow)
    }
}

#[cfg(test)]
mod step_tests {
    use super::*;
    use ndarray::array;

    /// Layout 0, 1, 3 on a line: Student-t numerators 1/2, 1/10 and 1/5.
    #[test]
    fn student_t_numerators_and_normalizer() {
        let mut q = Array2::from_elem((3, 3), f64::NAN);
        let sum = student_t(&array![[0.0], [1.0], [3.0]], &mut q).unwrap();
        let want = array![[0.0, 0.5, 0.1], [0.5, 0.0, 0.2], [0.1, 0.2, 0.0]];
        assert!((&q - &want).iter().all(|v| v.abs() < 1e-15), "{q}");
        assert!((sum - 1.6).abs() < 1e-15);
    }

    #[test]
    fn student_t_reports_an_overflowing_distance() {
        let mut q = Array2::zeros((2, 2));
        let outcome = student_t(&array![[-1e200], [1e200]], &mut q);
        assert!(matches!(outcome, Err(TsneError::NumericalOverflow)));
    }

    fn state(velocity: Array2<f64>, gains: Array2<f64>) -> Descent {
        Descent {
            y: array![[0.0], [1.0], [3.0]],
            velocity,
            gains,
            grad: Array2::zeros((3, 1)),
            q_num: Array2::zeros((3, 3)),
        }
    }

    /// One iteration by hand. Q = (0.3125, 0.0625, 0.125); with exaggeration 2
    /// the gradient is (-0.74, 0.455, 0.285).
    #[test]
    fn one_gradient_step_matches_the_hand_computed_values() {
        let p = array![[0.0, 0.3, 0.1], [0.3, 0.0, 0.1], [0.1, 0.1, 0.0]];
        let mut s = state(array![[-0.1], [-0.1], [0.1]], Array2::ones((3, 1)));
        gradient_step(&p, &mut s, 2.0, 0.5, 10.0).unwrap();
        let close = |a: &Array2<f64>, b: [f64; 3]| {
            assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-12), "{a}");
        };
        close(&s.grad, [-0.74, 0.455, 0.285]);
        // Gains shrink where gradient and velocity agree in sign, else grow.
        close(&s.gains, [0.8, 1.2, 0.8]);
        close(&s.velocity, [5.87, -5.51, -2.23]);
        // Positions 5.87, -4.51 and 0.77, re-centred on their mean 0.71.
        close(&s.y, [5.16, -5.22, 0.06]);
    }

    #[test]
    fn gains_do_not_shrink_below_their_floor() {
        let p = array![[0.0, 0.3, 0.1], [0.3, 0.0, 0.1], [0.1, 0.1, 0.0]];
        let mut s = state(
            array![[-0.1], [0.1], [0.1]],
            Array2::from_elem((3, 1), 0.01),
        );
        gradient_step(&p, &mut s, 2.0, 0.5, 10.0).unwrap();
        assert!(s.gains.iter().all(|&g| g == 0.01), "{}", s.gains);
    }
}
