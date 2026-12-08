use ndarray::{Array2, ArrayView2};
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;

use super::distance::DistanceMetric;
use super::error::UmapError;
use super::graph::{FuzzyGraph, find_sigma_from_dists, fuzzy_simplicial_set};
use super::init::{UmapInit, initial_embedding};
use super::layout::{Layout, find_ab_params, optimize_layout_from};
use super::nn::knn_search_observed;
use crate::Progress;
use crate::progress::{Checkpoints, Halt, Inner, Observe, Silent, Watch, halting, settle};
use std::ops::ControlFlow;

/// A fitted UMAP, returned by [`Umap::fit`]: the embedding, the
/// initialisation used, and what [`transform`](Self::transform) needs (the
/// training rows, the curve parameters `a` and `b`, and the neighbour count,
/// metric, seed and negative sample rate of the fit).
#[derive(Clone, Debug)]
pub struct UmapModel {
    embedding: Array2<f64>,
    init_used: UmapInit,
    training_data: Array2<f64>,
    n_features: usize,
    a: f64,
    b: f64,
    n_neighbors: usize,
    metric: DistanceMetric,
    random_state: u64,
    negative_sample_rate: usize,
    n_epochs_run: usize,
    stopped_early: bool,
}

/// Everything [`Umap::fit`] computes before the SGD epochs.
#[derive(Debug)]
struct Prepared {
    graph: FuzzyGraph,
    init: Array2<f64>,
    init_used: UmapInit,
    a: f64,
    b: f64,
    n_epochs: usize,
    rng: ChaCha8Rng,
}

/// umap-learn's default epoch count (umap_.py:1839-1843).
fn legacy_default_epochs(n_samples: usize) -> usize {
    if n_samples <= 10_000 { 500 } else { 200 }
}

/// UMAP dimensionality reduction.
///
/// Builder-pattern configuration; [`fit`](Self::fit) returns a [`UmapModel`]
/// that can embed new rows.
///
/// Results are reproducible for the same data, parameters, seed, platform and
/// build, but not guaranteed bit-identical across platforms (for example
/// native Linux and WebAssembly give visibly different layouts of equal
/// quality); see "Reproducibility" in the README.
#[derive(Clone, Debug)]
pub struct Umap {
    n_neighbors: usize,
    n_components: usize,
    min_dist: f64,
    spread: f64,
    metric: DistanceMetric,
    n_epochs: Option<usize>,
    learning_rate: f64,
    negative_sample_rate: usize,
    random_state: u64,
    init: UmapInit,
}

impl Default for Umap {
    fn default() -> Self {
        Self::new()
    }
}

impl Umap {
    /// Create a UMAP estimator with the default parameters.
    pub fn new() -> Self {
        Self {
            n_neighbors: 15,
            n_components: 2,
            min_dist: 0.1,
            spread: 1.0,
            metric: DistanceMetric::default(),
            n_epochs: None,
            learning_rate: 1.0,
            negative_sample_rate: 5,
            random_state: 0,
            init: UmapInit::Spectral,
        }
    }

    /// Number of nearest neighbours of each point in the fuzzy graph,
    /// **excluding the point itself** (default 15). umap-learn counts the
    /// point as its own first neighbour, so its `n_neighbors` is raso's plus
    /// one for the same number of other points (umap-learn's 15 is raso's 14).
    /// This converts the count; it does not make the graphs identical. The
    /// membership weights differ, more at small values, because raso's
    /// bandwidth search aims for log2(k) and umap-learn's for log2(k + 1), and
    /// duplicate points and ties in neighbour distance can make the graphs
    /// differ further. One neighbour more or fewer matters mainly on small or
    /// sparse data near a connectivity threshold, where it can add or remove
    /// the edges that join separate parts of the data.
    ///
    /// Must be less than the number of samples: [`fit`](Self::fit) returns
    /// [`UmapError::TooManyNeighbors`] otherwise, where umap-learn warns and
    /// truncates it to `n_samples - 1`.
    #[must_use]
    pub fn n_neighbors(mut self, n: usize) -> Self {
        self.n_neighbors = n;
        self
    }

    /// Dimension of the embedding (default 2). Must be at least 1.
    #[must_use]
    pub fn n_components(mut self, n: usize) -> Self {
        self.n_components = n;
        self
    }

    /// Minimum distance between embedded points (default 0.1). Must be finite,
    /// non-negative and at most `spread`, as umap-learn requires.
    #[must_use]
    pub fn min_dist(mut self, d: f64) -> Self {
        self.min_dist = d;
        self
    }

    /// Scale of the embedded points (default 1.0). Must be finite and
    /// positive, and at least `min_dist`.
    #[must_use]
    pub fn spread(mut self, s: f64) -> Self {
        self.spread = s;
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

    /// Number of optimisation epochs. By default 500 for up to 10,000
    /// samples and 200 above that, as in umap-learn.
    #[must_use]
    pub fn n_epochs(mut self, n: usize) -> Self {
        self.n_epochs = Some(n);
        self
    }

    /// Initial SGD learning rate (default 1.0). Must be finite and
    /// non-negative; 0 is accepted, as in umap-learn.
    #[must_use]
    pub fn learning_rate(mut self, lr: f64) -> Self {
        self.learning_rate = lr;
        self
    }

    /// Number of negative samples per positive edge sample (default 5).
    #[must_use]
    pub fn negative_sample_rate(mut self, rate: usize) -> Self {
        self.negative_sample_rate = rate;
        self
    }

    /// Seed for the random number generator (default 0, so results are
    /// deterministic either way).
    #[must_use]
    pub fn random_state(mut self, seed: u64) -> Self {
        self.random_state = seed;
        self
    }

    /// Initialisation of the embedding (default [`UmapInit::Spectral`]).
    #[must_use]
    pub fn init(mut self, init: UmapInit) -> Self {
        self.init = init;
        self
    }

    fn validate(&self, data: ArrayView2<'_, f64>) -> Result<(), UmapError> {
        let (n_samples, n_features) = data.dim();
        if n_samples == 0 {
            return Err(UmapError::EmptyInput);
        }
        if n_features == 0 {
            return Err(UmapError::ZeroFeatures);
        }
        if self.n_components == 0 {
            return Err(UmapError::InvalidComponents(0));
        }
        if !self.min_dist.is_finite() || self.min_dist < 0.0 {
            return Err(UmapError::InvalidMinDist(self.min_dist));
        }
        if !self.spread.is_finite() || self.spread <= 0.0 {
            return Err(UmapError::InvalidSpread(self.spread));
        }
        // umap-learn 0.6.0 umap_.py:2892-2893: min_dist must not exceed spread.
        if self.min_dist > self.spread {
            return Err(UmapError::MinDistAboveSpread {
                min_dist: self.min_dist,
                spread: self.spread,
            });
        }
        // umap_.py:2919-2920 rejects learning_rate < 0 and allows 0; raso also
        // rejects NaN and infinity.
        if !self.learning_rate.is_finite() || self.learning_rate < 0.0 {
            return Err(UmapError::InvalidLearningRate(self.learning_rate));
        }
        if !data.iter().all(|v| v.is_finite()) {
            return Err(UmapError::NonFiniteInput);
        }
        if self.n_neighbors == 0 {
            return Err(UmapError::InvalidNeighbors(0));
        }
        if self.n_neighbors >= n_samples {
            return Err(UmapError::TooManyNeighbors {
                n_neighbors: self.n_neighbors,
                n_samples,
            });
        }
        Ok(())
    }

    fn default_epochs(&self, n_samples: usize) -> usize {
        self.n_epochs.unwrap_or(legacy_default_epochs(n_samples))
    }

    /// Fit the model to data and return the embedding: [`fit`](Self::fit)
    /// followed by [`UmapModel::into_embedding`].
    pub fn fit_transform(&self, data: ArrayView2<'_, f64>) -> Result<Array2<f64>, UmapError> {
        Ok(self.fit(data)?.into_embedding())
    }

    /// Fit the model to data.
    pub fn fit(&self, data: ArrayView2<'_, f64>) -> Result<UmapModel, UmapError> {
        settle(self.fit_observed(data, &mut Checkpoints::new(Silent)))
    }

    /// [`fit`](Self::fit), calling `observer` with [`Progress`] at each
    /// checkpoint: a `Neighbors` segment in blocks of rows, `Eigensolver`
    /// segments for the spectral initialisation (one per Jacobi sweep or per
    /// block-solver run, and one per disconnected component), then one
    /// `Optimization` segment of `n_epochs` epochs.
    ///
    /// If the observer returns `ControlFlow::Break(())` before the first
    /// epoch completes, the fit returns [`UmapError::Interrupted`]; a stop in
    /// the spectral initialisation never falls back to a random start. After
    /// that, it returns the model at the last completed epoch, with
    /// [`stopped_early`](UmapModel::stopped_early) true. With an observer that
    /// always continues, the result is bit-identical to `fit`.
    ///
    /// [`Progress`]: crate::Progress
    pub fn fit_with<F>(
        &self,
        data: ArrayView2<'_, f64>,
        observer: F,
    ) -> Result<UmapModel, UmapError>
    where
        F: FnMut(&Progress) -> ControlFlow<()>,
    {
        settle(self.fit_observed(data, &mut Checkpoints::new(Watch(observer))))
    }

    /// [`fit_transform`](Self::fit_transform) with an observer, as
    /// [`fit_with`](Self::fit_with). The model is discarded, and with it
    /// [`stopped_early`](UmapModel::stopped_early); use `fit_with` to read it.
    pub fn fit_transform_with<F>(
        &self,
        data: ArrayView2<'_, f64>,
        observer: F,
    ) -> Result<Array2<f64>, UmapError>
    where
        F: FnMut(&Progress) -> ControlFlow<()>,
    {
        Ok(self.fit_with(data, observer)?.into_embedding())
    }

    fn fit_observed<O: Observe>(
        &self,
        data: ArrayView2<'_, f64>,
        checkpoints: &mut Checkpoints<O>,
    ) -> Result<UmapModel, Inner<UmapError>> {
        let Prepared {
            graph,
            init,
            init_used,
            a,
            b,
            n_epochs,
            mut rng,
        } = self.prepare(data, checkpoints)?;
        let Layout {
            embedding,
            epochs,
            stopped_early,
        } = halting(optimize_layout_from(
            init,
            &graph,
            n_epochs,
            a,
            b,
            self.learning_rate,
            self.negative_sample_rate,
            &mut rng,
            checkpoints,
        ))?;
        // A finite learning rate can still make the steps overflow; a model,
        // stopped early or not, never carries non-finite coordinates.
        if embedding.iter().any(|v| !v.is_finite()) {
            return Err(UmapError::NumericalOverflow.into());
        }
        Ok(UmapModel {
            n_epochs_run: epochs,
            stopped_early,
            embedding,
            init_used,
            training_data: data.to_owned(),
            n_features: data.ncols(),
            a,
            b,
            n_neighbors: self.n_neighbors,
            metric: self.metric,
            random_state: self.random_state,
            negative_sample_rate: self.negative_sample_rate,
        })
    }

    /// Validate, search neighbours, build the fuzzy graph, fit `a` and `b`
    /// and initialise the layout: everything before the SGD epochs.
    fn prepare<O: Observe>(
        &self,
        data: ArrayView2<'_, f64>,
        checkpoints: &mut Checkpoints<O>,
    ) -> Result<Prepared, Inner<UmapError>> {
        self.validate(data)?;

        let n_samples = data.nrows();
        let seed = self.random_state;

        let nn = halting(knn_search_observed(
            data,
            self.n_neighbors,
            self.metric,
            checkpoints,
        ))?;
        // Finite rows can still be at a non-finite distance (Euclidean or
        // cosine beyond about 1e154); a graph built from it would be wrong.
        if nn.distances.iter().any(|d| !d.is_finite()) {
            return Err(UmapError::NumericalOverflow.into());
        }
        let graph = fuzzy_simplicial_set(&nn, self.n_neighbors);
        let (a, b) = find_ab_params(self.spread, self.min_dist);
        let n_epochs = self.default_epochs(n_samples);

        // One stream for the initialisation and the optimiser's negative
        // sampling; with `UmapInit::Random` the draws match the earlier
        // random-only initialisation.
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let (init, init_used) = initial_embedding(
            self.init,
            data,
            self.metric,
            &graph,
            self.n_components,
            n_epochs,
            legacy_default_epochs(n_samples),
            &mut rng,
            checkpoints,
        )
        .map_err(|Halt| Inner::Halt)?;
        Ok(Prepared {
            graph,
            init,
            init_used,
            a,
            b,
            n_epochs,
            rng,
        })
    }
}

impl UmapModel {
    /// Transform new data points into the existing embedding space, with the
    /// neighbour count, metric, seed and negative sample rate of the fit.
    ///
    /// Each new row starts at the weighted mean of its `n_neighbors` nearest
    /// training rows' embedded positions and is refined for 100 epochs against
    /// the fixed training embedding. The weights and the refinement differ from
    /// umap-learn's `transform`: the nearest training row gets weight 1 (rho is
    /// its distance), and every epoch uses every neighbour of weight at least
    /// 1e-10, its gradient scaled by its weight, plus the fit's
    /// `negative_sample_rate` negative samples per row. See `docs/methods.md` (neighbour counts)
    /// for the comparison and measured consequences.
    pub fn transform(&self, data: ArrayView2<'_, f64>) -> Result<Array2<f64>, UmapError> {
        let state = self;
        let (n_new, n_features) = data.dim();
        if n_features != state.n_features {
            return Err(UmapError::FeatureMismatch {
                expected: state.n_features,
                got: n_features,
            });
        }

        if !data.iter().all(|v| v.is_finite()) {
            return Err(UmapError::NonFiniteInput);
        }

        let n_train = state.training_data.nrows();
        let k = self.n_neighbors.min(n_train);
        let seed = self.random_state;
        let mut rng = ChaCha8Rng::seed_from_u64(seed.wrapping_add(1));
        let n_components = state.embedding.ncols();

        let mut result = Array2::zeros((n_new, n_components));

        for qi in 0..n_new {
            let query = data.row(qi);

            // Find k nearest training neighbors
            let mut dists: Vec<(usize, f64)> = (0..n_train)
                .map(|ti| {
                    (
                        ti,
                        super::distance::metric_distance(
                            self.metric,
                            query,
                            state.training_data.row(ti),
                        ),
                    )
                })
                .collect();
            dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
            dists.truncate(k);

            // Compute weights (same smooth kNN kernel as graph construction)
            let rho = dists[0].1;
            let target = (k as f64).ln() / std::f64::consts::LN_2;
            let raw_dists: Vec<f64> = dists.iter().map(|&(_, d)| d).collect();
            let sigma = find_sigma_from_dists(&raw_dists, rho, target);

            let weights: Vec<f64> = dists
                .iter()
                .map(|&(_, d)| {
                    if d <= rho || sigma < 1e-10 {
                        1.0
                    } else {
                        (-(d - rho) / sigma).exp()
                    }
                })
                .collect();
            let w_sum: f64 = weights.iter().sum();

            // Initialize from weighted average of training embeddings
            for d in 0..n_components {
                let mut val = 0.0;
                for (wi, &(ti, _)) in dists.iter().enumerate() {
                    val += weights[wi] * state.embedding[[ti, d]];
                }
                result[[qi, d]] = if w_sum > 0.0 { val / w_sum } else { val };
            }

            // Refine with a few SGD epochs
            let n_refine = 100;
            let a = state.a;
            let b = state.b;
            for epoch in 0..n_refine {
                let alpha = 1.0 * (1.0 - f64::from(epoch) / f64::from(n_refine));
                for (wi, &(ti, _)) in dists.iter().enumerate() {
                    let w = weights[wi];
                    if w < 1e-10 {
                        continue;
                    }
                    let dist_sq: f64 = (0..n_components)
                        .map(|d| (result[[qi, d]] - state.embedding[[ti, d]]).powi(2))
                        .sum::<f64>()
                        .max(1e-10);

                    let grad_coeff =
                        -2.0 * a * b * dist_sq.powf(b - 1.0) / (1.0 + a * dist_sq.powf(b));

                    for d in 0..n_components {
                        let diff = result[[qi, d]] - state.embedding[[ti, d]];
                        let grad = (grad_coeff * diff * w).clamp(-4.0, 4.0);
                        result[[qi, d]] += alpha * grad;
                    }
                }
                // Negative samples
                for _ in 0..self.negative_sample_rate {
                    let ki = rng.random_range(0..n_train);
                    let dist_sq: f64 = (0..n_components)
                        .map(|d| (result[[qi, d]] - state.embedding[[ki, d]]).powi(2))
                        .sum::<f64>()
                        .max(1e-10);

                    let grad_coeff = 2.0 * b / ((0.001 + dist_sq) * (1.0 + a * dist_sq.powf(b)));

                    for d in 0..n_components {
                        let diff = result[[qi, d]] - state.embedding[[ki, d]];
                        let grad = (grad_coeff * diff).clamp(-4.0, 4.0);
                        result[[qi, d]] += alpha * grad;
                    }
                }
            }
        }

        Ok(result)
    }

    /// The initialisation the fit actually used.
    ///
    /// [`UmapInit::Spectral`] reports [`UmapInit::Random`] only when an
    /// eigensolver failed or did not converge (for the whole graph, for a
    /// component large enough to need one, or for the embedding of component
    /// centroids), or the whole graph has fewer than `n_components + 1`
    /// vertices. Components too small for a spectral layout are always placed
    /// at random within their region, as in umap-learn; that is part of the
    /// spectral layout and does not change this value.
    pub fn init_used(&self) -> UmapInit {
        self.init_used
    }

    /// Epochs of SGD run: the configured or default `n_epochs`, fewer if the
    /// fit was stopped early, and 0 when the graph had no edges.
    pub fn n_epochs_run(&self) -> usize {
        self.n_epochs_run
    }

    /// Whether an observer stopped the fit (see [`Umap::fit_with`]). The
    /// embedding is then the layout after [`n_epochs_run`](Self::n_epochs_run)
    /// epochs of a schedule planned for the full `n_epochs`: a stopped state,
    /// not what a fit with fewer epochs would give. It can still
    /// [`transform`](Self::transform).
    pub fn stopped_early(&self) -> bool {
        self.stopped_early
    }

    /// The embedding, shape `(n_samples, n_components)`.
    pub fn embedding(&self) -> &Array2<f64> {
        &self.embedding
    }

    /// The embedding, consuming the model.
    pub fn into_embedding(self) -> Array2<f64> {
        self.embedding
    }
}
