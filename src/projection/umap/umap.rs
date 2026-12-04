use ndarray::{Array2, ArrayView2};
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;

use super::distance::DistanceMetric;
use super::error::UmapError;
use super::graph::{FuzzyGraph, find_sigma_from_dists, fuzzy_simplicial_set};
use super::init::{UmapInit, initial_embedding};
use super::layout::{find_ab_params, optimize_layout_from};
use super::nn::knn_search;

#[derive(Debug)]
struct FittedState {
    #[allow(dead_code, reason = "kept with the fitted state; not read yet")]
    graph: FuzzyGraph,
    embedding: Array2<f64>,
    init_used: UmapInit,
    training_data: Array2<f64>,
    n_features: usize,
    a: f64,
    b: f64,
}

/// umap-learn's default epoch count (umap_.py:1839-1843).
fn legacy_default_epochs(n_samples: usize) -> usize {
    if n_samples <= 10_000 { 500 } else { 200 }
}

/// UMAP dimensionality reduction.
///
/// Builder-pattern configuration, then fit/transform on ndarray data.
#[derive(Debug)]
pub struct Umap {
    n_neighbors: usize,
    n_components: usize,
    min_dist: f64,
    spread: f64,
    metric: DistanceMetric,
    n_epochs: Option<usize>,
    learning_rate: f64,
    negative_sample_rate: usize,
    random_state: Option<u64>,
    init: UmapInit,
    state: Option<FittedState>,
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
            random_state: None,
            init: UmapInit::Spectral,
            state: None,
        }
    }

    /// Number of nearest neighbours in the fuzzy graph (default 15). Must be
    /// less than the number of samples: [`fit`](Self::fit) returns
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

    /// Seed for the random number generator. Without one the seed is 0, so
    /// results are deterministic either way.
    #[must_use]
    pub fn random_state(mut self, seed: u64) -> Self {
        self.random_state = Some(seed);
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

    /// Fit the model to data and return the embedding.
    pub fn fit_transform(&mut self, data: ArrayView2<'_, f64>) -> Result<Array2<f64>, UmapError> {
        self.fit(data)?;
        Ok(self
            .state
            .as_ref()
            .expect("fit populated the state")
            .embedding
            .clone())
    }

    /// Fit the model to data.
    pub fn fit(&mut self, data: ArrayView2<'_, f64>) -> Result<&mut Self, UmapError> {
        self.validate(data)?;

        let (n_samples, n_features) = data.dim();
        let seed = self.random_state.unwrap_or(0);

        let nn = knn_search(data, self.n_neighbors, self.metric);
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
        );
        let embedding = optimize_layout_from(
            init,
            &graph,
            n_epochs,
            a,
            b,
            self.learning_rate,
            self.negative_sample_rate,
            &mut rng,
        );

        self.state = Some(FittedState {
            graph,
            embedding,
            init_used,
            training_data: data.to_owned(),
            n_features,
            a,
            b,
        });

        Ok(self)
    }

    /// Transform new data points into the existing embedding space.
    pub fn transform(&self, data: ArrayView2<'_, f64>) -> Result<Array2<f64>, UmapError> {
        let state = self.state.as_ref().ok_or(UmapError::NotFitted)?;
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
        let seed = self.random_state.unwrap_or(0);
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

    /// The initialisation the last fit actually used. `None` before fitting.
    ///
    /// [`UmapInit::Spectral`] reports [`UmapInit::Random`] only when an
    /// eigensolver failed or did not converge (for the whole graph, for a
    /// component large enough to need one, or for the embedding of component
    /// centroids), or the whole graph has fewer than `n_components + 1`
    /// vertices. Components too small for a spectral layout are always placed
    /// at random within their region, as in umap-learn; that is part of the
    /// spectral layout and does not change this value.
    pub fn init_used(&self) -> Option<UmapInit> {
        self.state.as_ref().map(|s| s.init_used)
    }

    /// Access the fitted embedding, if available.
    pub fn embedding(&self) -> Option<&Array2<f64>> {
        self.state.as_ref().map(|s| &s.embedding)
    }
}
