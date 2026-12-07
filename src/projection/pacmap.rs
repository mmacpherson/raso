//! Pairwise Controlled Manifold Approximation Projection (PaCMAP).
//!
//! Uses exact Euclidean neighbors, local density rescaling, second-of-six
//! mid-near sampling, nonneighbor further pairs, and the original three-phase
//! rational losses with Adam. Unlike the authors' approximate-neighbor Python
//! implementation this implementation uses f64 and seeded ChaCha8 sampling.
//! Preprocessing and the default PCA start follow pacmap 0.9.1 (see
//! [`Pacmap`]). Exact pair search costs O(n² d) time and O(n²) storage;
//! optimization costs O(n k q) per iteration.
use crate::Progress;
use crate::linalg::{solver_error, symmetric_eigen_observed};
use crate::pairwise::{euclidean_hypot, nearest_first, symmetric_matrix_observed};
use crate::progress::{Checkpoints, Observe, Phase, ROW_BLOCK, Silent, Total, Watch, row_blocks};
use crate::projection::pca::{Pca, PcaError, SvdError, TruncatedSvd};
use ndarray::{Array2, ArrayView2, ArrayViewMut2};
use rand::{Rng, SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;
use std::ops::ControlFlow;
use thiserror::Error;

pub(crate) mod objective;
use objective::{PairKind, pair_objective_gradient, phase_weights};

/// Invalid parameters, invalid input or a numerical failure while fitting PaCMAP.
#[derive(Debug, Clone, PartialEq, Error)]
#[non_exhaustive]
pub enum PacmapError {
    /// The observer passed to a `fit_with` method asked to stop before the
    /// fit had a usable model.
    #[error("the fit was stopped before it had a usable model")]
    Interrupted,

    /// Input has fewer than two samples or zero features.
    #[error("PaCMAP requires at least two samples and one feature")]
    InvalidShape,
    /// `n_components` or `n_neighbors` is zero.
    #[error("n_components and n_neighbors must be positive")]
    InvalidDimensions,
    /// Input contains NaN or infinite values.
    #[error("input contains nonfinite values")]
    NonFiniteInput,
    /// `mn_ratio` or `fp_ratio` is negative or not finite.
    #[error("pair ratios must be finite and nonnegative")]
    InvalidRatio,
    /// `learning_rate` is not finite and positive.
    #[error("learning rate must be finite and positive")]
    InvalidLearningRate,
    /// The phase lengths in `num_iters` sum to zero or overflow `usize`.
    #[error("iteration counts must have a positive, representable sum")]
    InvalidIterations,
    /// A distance, the SVD reduction, the PCA start or the optimised layout is
    /// not finite, or a nonzero distance underflows to zero when normalized.
    #[error("distance or optimizer state cannot be represented reliably in f64")]
    NumericalOverflow,
    /// The eigensolver for the SVD reduction or the PCA start did not converge.
    #[error("eigensolver for the SVD reduction or PCA start did not converge")]
    NoConvergence,
}

/// How the layout is initialised before optimisation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum PacmapInit {
    /// pacmap 0.9.1's default (`init="pca"`): 0.01 times the first
    /// `n_components` principal-component scores of the preprocessed data.
    /// When the input was reduced by SVD these are its first score columns.
    /// Falls back to [`PacmapInit::Random`] when the preprocessed data have
    /// fewer than `n_components` dimensions or samples, or a start column is
    /// constant (the reference raises an error or starts degenerate there).
    #[default]
    Pca,
    /// Standard normal times 1e-4 per coordinate, drawn from the seeded
    /// ChaCha8 stream after pair sampling (`init="random"`; not NumPy's draws).
    Random,
}

/// Columns kept by the SVD reduction above [`SVD_THRESHOLD`] features.
const SVD_COMPONENTS: usize = 100;
/// Feature count above which (strictly) the input is reduced by SVD.
const SVD_THRESHOLD: usize = 100;

/// Directed sample pairs; the same unordered pair may occur in both directions.
///
/// Each kind is an `(m, 2)` array whose rows are `[i, j]`, grouped by `i` in
/// sample order, the layout of pacmap's `pair_neighbors`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PairSet {
    neighbors: Array2<usize>,
    mid_near: Array2<usize>,
    further: Array2<usize>,
}

impl PairSet {
    /// Neighbour pairs `[i, j]`: the candidates nearest to sample `i` by
    /// density-scaled distance.
    pub fn neighbors(&self) -> &Array2<usize> {
        &self.neighbors
    }
    /// Mid-near pairs `[i, j]`: the second closest of up to six samples drawn
    /// at random.
    pub fn mid_near(&self) -> &Array2<usize> {
        &self.mid_near
    }
    /// Further pairs `[i, j]`: random samples other than `i` and its neighbours.
    pub fn further(&self) -> &Array2<usize> {
        &self.further
    }
}

/// `[i, j]` rows as an `(m, 2)` array.
fn pair_array(pairs: &[[usize; 2]]) -> Array2<usize> {
    Array2::from_shape_fn((pairs.len(), 2), |(row, side)| pairs[row][side])
}

/// Seeded exact-neighbor PaCMAP. Pair counts follow pacmap 0.9.1: ratios
/// scale the requested `n_neighbors` and round half to even, counts clamp to
/// the available distinct candidates, and when neighbour, mid-near and further
/// counts together reach the sample count all three are rebalanced from the
/// ratios (`n = 20` with the defaults gives 5/2/11; see `pair_counts`).
/// For fewer than six candidates a mid-near draw uses all available candidates
/// and takes the second closest (the only candidate if just one remains).
///
/// Preprocessing follows pacmap 0.9.1's `preprocess_X` (pacmap.py:367-391):
///
/// - With [`apply_pca`](Pacmap::apply_pca) (the default) and more than 100
///   features (strictly), the columns are centred and reduced to
///   `min(100, n)` dimensions by a deterministic truncated SVD; pairs are sampled on
///   the SVD scores. The reference uses scikit-learn's randomized
///   `TruncatedSVD` in float32, so its reduction is approximate and its pairs
///   vary slightly with its seed.
/// - Otherwise the reference subtracts the global minimum, divides by the
///   global maximum and centres the columns. That only scales all distances
///   by one factor, which the distance normalization below removes, so pairs
///   are sampled on the input itself (keeping its dynamic-range checks); the
///   scaled data are used for the PCA start only.
///
/// The default start is [`PacmapInit::Pca`]. raso 0.3.0 always used the
/// random start and never reduced: `apply_pca(false)` with
/// `init(PacmapInit::Random)` restores that preprocessing and start. It does
/// not restore 0.3.0's results for every input, because the pair counts now
/// follow pacmap 0.9.1 (half-to-even rounding of `n_neighbors * ratio`, and
/// rebalancing when the counts reach `n`; with the defaults that changes
/// every `n` from 3 to 34).
///
/// Input distances are normalized globally before local density scaling, so
/// changing input units does not change the effective sigma floor. Distances
/// whose dynamic range cannot be represented after normalization return an
/// error rather than silently treating distinct samples as duplicates.
#[derive(Clone, Debug)]
pub struct Pacmap {
    n_components: usize,
    n_neighbors: usize,
    mn_ratio: f64,
    fp_ratio: f64,
    learning_rate: f64,
    num_iters: [usize; 3],
    seed: u64,
    apply_pca: bool,
    init: PacmapInit,
}

/// A fitted PaCMAP layout, returned by [`Pacmap::fit`]: the embedding and the
/// pairs it was optimised on. PaCMAP defines no out-of-sample transform.
#[derive(Clone, Debug)]
pub struct PacmapModel {
    embedding: Array2<f64>,
    pairs: PairSet,
    n_iter: usize,
    stopped_early: bool,
}

impl PacmapModel {
    /// Fitted layout, shape `(n_samples, n_components)`.
    pub fn embedding(&self) -> &Array2<f64> {
        &self.embedding
    }
    /// Pairs sampled by the fit.
    pub fn pairs(&self) -> &PairSet {
        &self.pairs
    }
    /// Adam iterations run: the sum of `num_iters`, fewer if the fit was
    /// stopped early.
    pub fn n_iter(&self) -> usize {
        self.n_iter
    }
    /// Whether an observer stopped the fit (see [`Pacmap::fit_with`]). The
    /// layout is then the state after [`n_iter`](Self::n_iter) iterations of
    /// the original three-phase schedule: a stopped state, not what a fit with
    /// shorter phases would give.
    pub fn stopped_early(&self) -> bool {
        self.stopped_early
    }
    /// The layout, consuming the model.
    pub fn into_embedding(self) -> Array2<f64> {
        self.embedding
    }
}
impl Default for Pacmap {
    fn default() -> Self {
        Self::new()
    }
}
impl Pacmap {
    /// Create a PaCMAP with raso's defaults: 2 components, 10
    /// neighbours, `mn_ratio` 0.5, `fp_ratio` 2.0, learning rate 1.0, phases
    /// of 100, 100 and 250 iterations, SVD reduction on and the PCA start, as
    /// in pacmap 0.9.1; and seed 0, raso's own choice for deterministic
    /// results (pacmap's `random_state` defaults to `None`).
    pub fn new() -> Self {
        Self {
            n_components: 2,
            n_neighbors: 10,
            mn_ratio: 0.5,
            fp_ratio: 2.0,
            learning_rate: 1.0,
            num_iters: [100, 100, 250],
            seed: 0,
            apply_pca: true,
            init: PacmapInit::Pca,
        }
    }
    /// Set the number of output dimensions (default 2); must be positive.
    #[must_use]
    pub fn n_components(mut self, n: usize) -> Self {
        self.n_components = n;
        self
    }
    /// Set the requested number of neighbour pairs per sample (default 10);
    /// must be positive. Small inputs get fewer; see [`Pacmap`]. Neighbours
    /// exclude the sample itself, as in pacmap: the same value gives the same
    /// count of neighbour pairs.
    #[must_use]
    pub fn n_neighbors(mut self, n: usize) -> Self {
        self.n_neighbors = n;
        self
    }
    /// Set the ratio of mid-near pairs to the requested `n_neighbors`
    /// (default 0.5); must be finite and nonnegative.
    #[must_use]
    pub fn mn_ratio(mut self, v: f64) -> Self {
        self.mn_ratio = v;
        self
    }
    /// Set the ratio of further pairs to the requested `n_neighbors`
    /// (default 2.0); must be finite and nonnegative.
    #[must_use]
    pub fn fp_ratio(mut self, v: f64) -> Self {
        self.fp_ratio = v;
        self
    }
    /// Set the Adam learning rate (default 1.0); must be finite and positive.
    #[must_use]
    pub fn learning_rate(mut self, v: f64) -> Self {
        self.learning_rate = v;
        self
    }
    /// Set the iteration counts of the three weight phases (default
    /// `[100, 100, 250]`); their sum must be positive. The phases weight
    /// neighbour, mid-near and further pairs as the original PaCMAP schedule
    /// does (`phase_weights` in the source).
    #[must_use]
    pub fn num_iters(mut self, v: [usize; 3]) -> Self {
        self.num_iters = v;
        self
    }
    /// Set the seed for pair sampling and the random start (default 0).
    #[must_use]
    pub fn random_state(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
    /// Reduce inputs with more than 100 features to 100 dimensions by
    /// centred truncated SVD before pair sampling (default `true`, as
    /// pacmap's `apply_pca`). Inputs with at most 100 features are unaffected.
    #[must_use]
    pub fn apply_pca(mut self, apply: bool) -> Self {
        self.apply_pca = apply;
        self
    }
    /// Initialisation of the layout (default [`PacmapInit::Pca`]).
    #[must_use]
    pub fn init(mut self, init: PacmapInit) -> Self {
        self.init = init;
        self
    }
    /// Sample pairs and optimise the layout.
    pub fn fit(&self, data: ArrayView2<'_, f64>) -> Result<PacmapModel, PacmapError> {
        self.fit_observed(data, &mut Checkpoints::new(Silent))
    }
    /// [`fit`](Self::fit), calling `observer` with [`Progress`] at each
    /// checkpoint: `Eigensolver` segments when the input is reduced (above 100
    /// features), a `Neighbors` segment for the distances and an `Affinities`
    /// segment for the pair sampling, each in blocks of rows, `Eigensolver`
    /// segments for a PCA start, then one `Optimization` segment of all Adam
    /// iterations.
    ///
    /// If the observer returns `ControlFlow::Break(())` before the first
    /// iteration completes, the fit returns [`PacmapError::Interrupted`]; a
    /// stop in the PCA start never falls back to a random start. After that,
    /// it returns the model at the last completed iteration, with
    /// [`stopped_early`](PacmapModel::stopped_early) true. With an observer
    /// that always continues, the result is bit-identical to `fit`.
    ///
    /// [`Progress`]: crate::Progress
    pub fn fit_with<F>(
        &self,
        data: ArrayView2<'_, f64>,
        observer: F,
    ) -> Result<PacmapModel, PacmapError>
    where
        F: FnMut(&Progress) -> ControlFlow<()>,
    {
        self.fit_observed(data, &mut Checkpoints::new(Watch(observer)))
    }
    fn fit_observed<O: Observe>(
        &self,
        data: ArrayView2<'_, f64>,
        checkpoints: &mut Checkpoints<O>,
    ) -> Result<PacmapModel, PacmapError> {
        let (pairs, start, total) = self.prepare(data, checkpoints)?;
        let (embedding, n_iter, stopped_early) =
            self.optimize(&pairs, start, total, checkpoints)?;
        Ok(PacmapModel {
            embedding,
            pairs,
            n_iter,
            stopped_early,
        })
    }
    /// Fit the model and return the embedding: [`fit`](Self::fit) followed by
    /// [`PacmapModel::into_embedding`].
    pub fn fit_transform(&self, data: ArrayView2<'_, f64>) -> Result<Array2<f64>, PacmapError> {
        Ok(self.fit(data)?.into_embedding())
    }
    /// [`fit_transform`](Self::fit_transform) with an observer, as
    /// [`fit_with`](Self::fit_with). The model is discarded, and with it
    /// [`stopped_early`](PacmapModel::stopped_early); use `fit_with` to read it.
    pub fn fit_transform_with<F>(
        &self,
        data: ArrayView2<'_, f64>,
        observer: F,
    ) -> Result<Array2<f64>, PacmapError>
    where
        F: FnMut(&Progress) -> ControlFlow<()>,
    {
        Ok(self.fit_with(data, observer)?.into_embedding())
    }
    /// Validate, reduce, sample pairs and build the start layout: everything
    /// before the Adam phases. Returns the pairs, the start and the total
    /// iteration count.
    fn prepare<O: Observe>(
        &self,
        data: ArrayView2<'_, f64>,
        checkpoints: &mut Checkpoints<O>,
    ) -> Result<(PairSet, Array2<f64>, usize), PacmapError> {
        let (n, d) = data.dim();
        if n < 2 || d == 0 {
            return Err(PacmapError::InvalidShape);
        }
        if self.n_components == 0 || self.n_neighbors == 0 {
            return Err(PacmapError::InvalidDimensions);
        }
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 {
            return Err(PacmapError::InvalidLearningRate);
        }
        if [self.mn_ratio, self.fp_ratio]
            .iter()
            .any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err(PacmapError::InvalidRatio);
        }
        let total = self
            .num_iters
            .into_iter()
            .try_fold(0_usize, usize::checked_add)
            .filter(|&n| n > 0)
            .ok_or(PacmapError::InvalidIterations)?;
        if !data.iter().all(|v| v.is_finite()) {
            return Err(PacmapError::NonFiniteInput);
        }
        let reduced = if self.apply_pca && d > SVD_THRESHOLD {
            Some(svd_reduce(data, checkpoints)?)
        } else {
            None
        };
        let search = match &reduced {
            Some(r) => r.view(),
            None => data.view(),
        };
        let mut rng = ChaCha8Rng::seed_from_u64(self.seed);
        let pairs = sample_pairs(
            search,
            self.n_neighbors,
            self.mn_ratio,
            self.fp_ratio,
            &mut rng,
            checkpoints,
        )?;
        let start = match self.init {
            // A stop in the PCA start is an error here, never `Ok(None)`, so
            // it cannot become a random start.
            PacmapInit::Pca => pca_start(data, reduced.as_ref(), self.n_components, checkpoints)?,
            PacmapInit::Random => None,
        };
        let y = start.unwrap_or_else(|| {
            Array2::from_shape_fn((n, self.n_components), |_| {
                let u = rng.random::<f64>().max(f64::MIN_POSITIVE);
                (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * rng.random::<f64>()).cos() * 1e-4
            })
        });
        Ok((pairs, y, total))
    }
    /// One Adam iteration: the pair gradients, the step and the re-centring.
    /// Not generic over the observer, so `fit` and `fit_with` run the same
    /// compiled loop (a per-observer copy compiled ~25% more instructions).
    fn iteration(
        &self,
        pairs: &PairSet,
        y: &mut Array2<f64>,
        grad: &mut Array2<f64>,
        adam: &mut Adam,
        iter: usize,
    ) -> Result<(), PacmapError> {
        let n = y.nrows();
        let weights = phase_weights(iter, self.num_iters);
        grad.fill(0.0);
        self.gradient(pairs, y.view(), grad.view_mut(), weights)?;
        adam.step(y, grad.view(), self.learning_rate)?;
        for mut column in y.columns_mut() {
            let mean = column.iter().map(|v| v / n as f64).sum::<f64>();
            for value in &mut column {
                *value -= mean;
            }
        }
        if !y.iter().all(|v| v.is_finite()) {
            return Err(PacmapError::NumericalOverflow);
        }
        Ok(())
    }
    /// Accumulate the weighted pair gradients into `grad`. The views come by
    /// value, so their shapes and strides stay in registers through the
    /// stores into `grad`.
    fn gradient(
        &self,
        pairs: &PairSet,
        y: ArrayView2<'_, f64>,
        mut grad: ArrayViewMut2<'_, f64>,
        weights: [f64; 3],
    ) -> Result<(), PacmapError> {
        for (edges, kind, weight) in [
            (&pairs.neighbors, PairKind::Neighbor, weights[0]),
            (&pairs.mid_near, PairKind::MidNear, weights[1]),
            (&pairs.further, PairKind::Further, weights[2]),
        ] {
            if weight == 0.0 {
                continue;
            }
            for pair in edges.rows() {
                let (i, j) = (pair[0], pair[1]);
                let sq = (0..self.n_components)
                    .map(|k| (y[[i, k]] - y[[j, k]]).powi(2))
                    .sum::<f64>();
                if !sq.is_finite() {
                    return Err(PacmapError::NumericalOverflow);
                }
                let (_, mult) = pair_objective_gradient(sq, kind, weight);
                for k in 0..self.n_components {
                    let g = mult * (y[[i, k]] - y[[j, k]]);
                    grad[[i, k]] += g;
                    grad[[j, k]] -= g;
                }
            }
        }
        Ok(())
    }
    /// The three Adam phases over `total` iterations from the start layout
    /// `y`, re-centring the columns after each step.
    fn optimize<O: Observe>(
        &self,
        pairs: &PairSet,
        mut y: Array2<f64>,
        total: usize,
        checkpoints: &mut Checkpoints<O>,
    ) -> Result<(Array2<f64>, usize, bool), PacmapError> {
        let mut adam = Adam::new(y.dim());
        let mut grad = Array2::<f64>::zeros(y.dim());
        checkpoints
            .enter(Phase::Optimization, Total::Exact(total))
            .map_err(|_| PacmapError::Interrupted)?;
        for iter in 0..total {
            self.iteration(pairs, &mut y, &mut grad, &mut adam, iter)?;
            // A stop here keeps this iteration's recentred, finite layout.
            if checkpoints.step().is_err() {
                return Ok((y, iter + 1, true));
            }
        }
        Ok((y, total, false))
    }
}

struct Adam {
    first: Array2<f64>,
    second: Array2<f64>,
    beta1_power: f64,
    beta2_power: f64,
}
impl Adam {
    fn new(shape: (usize, usize)) -> Self {
        Self {
            first: Array2::zeros(shape),
            second: Array2::zeros(shape),
            beta1_power: 1.0,
            beta2_power: 1.0,
        }
    }
    fn step(
        &mut self,
        position: &mut Array2<f64>,
        gradient: ArrayView2<'_, f64>,
        learning_rate: f64,
    ) -> Result<(), PacmapError> {
        self.beta1_power *= 0.9;
        self.beta2_power *= 0.999;
        let rate = learning_rate * (1.0 - self.beta2_power).sqrt() / (1.0 - self.beta1_power);
        for (((a, m), v), g) in position
            .iter_mut()
            .zip(self.first.iter_mut())
            .zip(self.second.iter_mut())
            .zip(gradient.iter())
        {
            *m += 0.1 * (*g - *m);
            *v += 0.001 * (g * g - *v);
            *a -= rate * *m / (v.sqrt() + 1e-7);
            if !a.is_finite() || !m.is_finite() || !v.is_finite() {
                return Err(PacmapError::NumericalOverflow);
            }
        }
        Ok(())
    }
}

/// Centred truncated SVD scores, `min(100, n)` columns, as the reference's
/// `TruncatedSVD(100).fit_transform(X - mean)` but deterministic. Uses raso's
/// [`TruncatedSvd`] (`XᵀX`, d×d) when `d <= n` and the n×n Gram matrix
/// otherwise, with the same sign rule: each axis's largest-magnitude feature
/// loading is positive.
fn svd_reduce<O: Observe>(
    data: ArrayView2<'_, f64>,
    checkpoints: &mut Checkpoints<O>,
) -> Result<Array2<f64>, PacmapError> {
    let (n, d) = data.dim();
    let centred = centre_columns(data)?;
    let k = SVD_COMPONENTS.min(n).min(d);
    if d <= n {
        return TruncatedSvd::new()
            .n_components(k)
            .fit_observed(centred.view(), checkpoints)
            .and_then(|svd| svd.transform(centred.view()))
            .map_err(|e| match e {
                // A stop stays a stop; it is not a numerical failure.
                SvdError::Interrupted => PacmapError::Interrupted,
                SvdError::NoConvergence => PacmapError::NoConvergence,
                _ => PacmapError::NumericalOverflow,
            });
    }
    gram_scores(&centred, k, checkpoints)
}

/// Columns minus their means; the mean of scaled values keeps sums finite.
fn centre_columns(data: ArrayView2<'_, f64>) -> Result<Array2<f64>, PacmapError> {
    let mut centred = data.to_owned();
    let n = data.nrows() as f64;
    for mut column in centred.columns_mut() {
        let scale = column.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
        if scale == 0.0 {
            continue;
        }
        let mean = column.iter().map(|v| v / scale).sum::<f64>() / n * scale;
        column.mapv_inplace(|v| v - mean);
    }
    if centred.iter().any(|v| !v.is_finite()) {
        return Err(PacmapError::NumericalOverflow);
    }
    Ok(centred)
}

/// Leading `k` SVD scores `U Σ` from the eigenvectors of `X Xᵀ`, for wide input.
fn gram_scores<O: Observe>(
    centred: &Array2<f64>,
    k: usize,
    checkpoints: &mut Checkpoints<O>,
) -> Result<Array2<f64>, PacmapError> {
    let (n, d) = centred.dim();
    let scale = centred.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
    let scale = if scale == 0.0 { 1.0 } else { scale };
    let x = centred.mapv(|v| v / scale);
    let (values, vectors) = symmetric_eigen_observed(x.dot(&x.t()), checkpoints)
        .map_err(solver_error(PacmapError::NoConvergence))?;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
    let mut scores = Array2::zeros((n, k));
    for (column, &idx) in order.iter().take(k).enumerate() {
        let u = vectors.column(idx);
        // Feature loadings v ∝ Xᵀu fix the sign as TruncatedSvd does.
        let loadings = x.t().dot(&u);
        let pivot = (0..d)
            .max_by(|&a, &b| loadings[a].abs().total_cmp(&loadings[b].abs()))
            .expect("d > 0");
        let sign = if loadings[pivot] < 0.0 { -1.0 } else { 1.0 };
        let singular = values[idx].max(0.0).sqrt() * scale;
        scores
            .column_mut(column)
            .assign(&u.mapv(|v| sign * v * singular));
    }
    if scores.iter().any(|v| !v.is_finite()) {
        return Err(PacmapError::NumericalOverflow);
    }
    Ok(scores)
}

/// The reference's PCA start (pacmap.py:793-797), or `None` to start randomly.
///
/// After the SVD reduction: 0.01 times its first `n_components` columns.
/// Otherwise: 0.01 times PCA scores of `(x - min) / (max - min)`, the global
/// min-max scaling of `preprocess_X` (its column centring is PCA's own).
fn pca_start<O: Observe>(
    data: ArrayView2<'_, f64>,
    reduced: Option<&Array2<f64>>,
    n_components: usize,
    checkpoints: &mut Checkpoints<O>,
) -> Result<Option<Array2<f64>>, PacmapError> {
    let scores = if let Some(reduced) = reduced {
        if n_components > reduced.ncols() {
            return Ok(None);
        }
        reduced.slice(ndarray::s![.., ..n_components]).to_owned()
    } else {
        if n_components > data.nrows().min(data.ncols()) {
            return Ok(None);
        }
        let (min, max) = data
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| {
                (lo.min(v), hi.max(v))
            });
        // Halving first keeps max - min finite; the quotient is unchanged.
        let range = max * 0.5 - min * 0.5;
        if range == 0.0 {
            return Ok(None);
        }
        let scaled = data.mapv(|v| (v * 0.5 - min * 0.5) / range);
        match Pca::new()
            .n_components(n_components)
            .fit_observed(scaled.view(), checkpoints)
            .and_then(|pca| pca.transform(scaled.view()))
        {
            Ok(scores) => scores,
            // A stop stays a stop: never a numerical failure or `Ok(None)`.
            Err(PcaError::Interrupted) => return Err(PacmapError::Interrupted),
            Err(PcaError::NoConvergence) => return Err(PacmapError::NoConvergence),
            Err(_) => return Err(PacmapError::NumericalOverflow),
        }
    };
    let start = scores.mapv(|v| 0.01 * v);
    let degenerate = start.columns().into_iter().any(|column| {
        let first = column[0];
        column.iter().all(|&v| v == first)
    });
    if degenerate || start.iter().any(|v| !v.is_finite()) {
        return Ok(None);
    }
    Ok(Some(start))
}

/// Per-sample pair counts for `n` samples, as pacmap 0.9.1 decides them.
///
/// Returns `(neighbors, candidates, mid_near, further)`, where `candidates`
/// is how many nearest samples are rescored when choosing neighbours.
///
/// 1. Clamp: `k = min(requested, n-1)`;
///    `mn = min(round(requested·mn_ratio), n-1)`;
///    `fp = min(round(requested·fp_ratio), n-1-k)`, rounding half to even like
///    Python's `round` (`PaCMAP.decide_num_pairs`). The ratios scale the
///    requested count, before it is clamped to `n-1`.
/// 2. Rebalance: if `k + mn + fp >= n`, recompute all three from the ratios
///    with truncation: `s = 1 + mn_ratio + fp_ratio`, `k = ⌊n/s⌋`,
///    `mn = ⌊n/s·mn_ratio⌋`, `fp = ⌊n/s·fp_ratio⌋` (so `n = 20` with the
///    defaults gives 5/2/11).
/// 3. Candidates: `min(k + 50, n-1)` with this `k` (`generate_pair`).
/// 4. If the sum still reaches `n` (only possible with equality), rebalance
///    once more using the ratios implied by the counts, `mn/k` and `fp/k`, as
///    `generate_pair` does.
///
/// Where the reference raises an error because rebalancing leaves no
/// neighbour (`n < 1 + mn_ratio + fp_ratio`, such as `n <= 3` with the
/// defaults), this keeps the clamped counts of step 1 instead. A further
/// count of zero is accepted, as `fp_ratio = 0` is.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "ratios are validated finite and nonnegative, so every product is \
              nonnegative; the casts deliberately saturate (an overflowing product \
              becomes usize::MAX) and truncate, and each count is then clamped to \
              n - 1 or rebalanced to sum to at most n"
)]
fn pair_counts(
    n: usize,
    requested: usize,
    mn_ratio: f64,
    fp_ratio: f64,
) -> (usize, usize, usize, usize) {
    let scaled = |ratio: f64| (requested as f64 * ratio).round_ties_even() as usize;
    let k = requested.min(n - 1);
    let mn = scaled(mn_ratio).min(n - 1);
    let fp = scaled(fp_ratio).min(n - 1 - k);
    let base = n as f64 / (1.0 + mn_ratio + fp_ratio);
    if k + mn + fp < n || (base as usize) == 0 {
        return (k, k.saturating_add(50).min(n - 1), mn, fp);
    }
    let (k, mn, fp) = (
        base as usize,
        (base * mn_ratio) as usize,
        (base * fp_ratio) as usize,
    );
    let candidates = k.saturating_add(50).min(n - 1);
    let (k, mn, fp) = if k + mn + fp >= n {
        let (mn_r, fp_r) = (mn as f64 / k as f64, fp as f64 / k as f64);
        let k = (n as f64 / (1.0 + mn_r + fp_r)) as usize;
        (k, (k as f64 * mn_r) as usize, (k as f64 * fp_r) as usize)
    } else {
        (k, mn, fp)
    };
    // The rebalanced sum is at most n, so fp < n - k unless mn_ratio is zero,
    // which never triggers rebalancing; the clamp only guards the slice below.
    (k, candidates, mn, fp.min(n - 1 - k))
}

fn sample_pairs<O: Observe>(
    data: ArrayView2<'_, f64>,
    requested: usize,
    mn_ratio: f64,
    fp_ratio: f64,
    rng: &mut ChaCha8Rng,
    checkpoints: &mut Checkpoints<O>,
) -> Result<PairSet, PacmapError> {
    let n = data.nrows();
    let (k, candidate_count, mn_count, fp_count) = pair_counts(n, requested, mn_ratio, fp_ratio);
    // Compute differences per pair before scaling. A shared origin can erase
    // local geometry if that origin is a very distant outlier; scaling raw
    // coordinates can also erase variation beside a huge constant column.
    let mut distance = symmetric_matrix_observed(
        n,
        |i, j| euclidean_hypot(data.row(i), data.row(j)),
        checkpoints,
    )
    .map_err(|_| PacmapError::Interrupted)?;
    if distance.iter().any(|d| !d.is_finite()) {
        return Err(PacmapError::NumericalOverflow);
    }
    let max_distance = distance.iter().copied().fold(0.0_f64, f64::max);
    if max_distance > 0.0 {
        for value in &mut distance {
            let normalized = *value / max_distance;
            if *value > 0.0 && normalized == 0.0 {
                return Err(PacmapError::NumericalOverflow);
            }
            *value = normalized;
        }
    }
    let ranked = rank_neighbors(&distance);
    let mut sampler = PairSampler::default();
    let stopped = |_| PacmapError::Interrupted;
    checkpoints
        .enter(Phase::Affinities, Total::Exact(row_blocks(n)))
        .map_err(stopped)?;
    for i in 0..n {
        sampler.row(
            i,
            &distance,
            &ranked,
            (k, candidate_count, mn_count, fp_count),
            rng,
        );
        if (i + 1) % ROW_BLOCK == 0 || i + 1 == n {
            checkpoints.step().map_err(stopped)?;
        }
    }
    Ok(PairSet {
        neighbors: pair_array(&sampler.neighbors),
        mid_near: pair_array(&sampler.mid_near),
        further: pair_array(&sampler.further),
    })
}

/// Each sample's other samples nearest first, and its scale `sigma`.
struct Ranked {
    sorted: Vec<Vec<usize>>,
    sigma: Vec<f64>,
}

/// The neighbour ranking behind PaCMAP's pairs. Not generic over the
/// observer, so `fit` and `fit_with` run the same compiled sorts.
fn rank_neighbors(distance: &Array2<f64>) -> Ranked {
    let n = distance.nrows();
    let sorted: Vec<Vec<usize>> = (0..n)
        .map(|i| {
            let mut row: Vec<_> = (0..n).filter(|&j| j != i).collect();
            row.sort_by(|&a, &b| nearest_first((distance[[i, a]], a), (distance[[i, b]], b)));
            row
        })
        .collect();
    // Fourth through sixth nearest other samples, or available tail for tiny n.
    let sigma: Vec<_> = (0..n)
        .map(|i| {
            let end = (n - 1).min(6);
            let start = 3.min(end - 1);
            (sorted[i][start..end]
                .iter()
                .map(|&j| distance[[i, j]])
                .sum::<f64>()
                / (end - start) as f64)
                .max(1e-10)
        })
        .collect();
    Ranked { sorted, sigma }
}

/// The pairs sampled so far, one row at a time.
#[derive(Default)]
struct PairSampler {
    neighbors: Vec<[usize; 2]>,
    mid_near: Vec<[usize; 2]>,
    further: Vec<[usize; 2]>,
}

impl PairSampler {
    /// Sample row `i`'s neighbour, mid-near and further pairs. Not generic
    /// over the observer, for the same reason as [`rank_neighbors`].
    fn row(
        &mut self,
        i: usize,
        distance: &Array2<f64>,
        ranked: &Ranked,
        (k, candidate_count, mn_count, fp_count): (usize, usize, usize, usize),
        rng: &mut ChaCha8Rng,
    ) {
        let n = distance.nrows();
        let Ranked { sorted, sigma } = ranked;
        let mut candidates = sorted[i][..candidate_count].to_vec();
        candidates.sort_by(|&a, &b| {
            let score = |j| distance[[i, j]] / sigma[i].sqrt() / sigma[j].sqrt();
            nearest_first((score(a), a), (score(b), b))
        });
        let neighbors = &candidates[..k];
        self.neighbors.extend(neighbors.iter().map(|&j| [i, j]));
        let mut remaining: Vec<_> = (0..n).filter(|&j| j != i).collect();
        for _ in 0..mn_count {
            remaining.shuffle(rng);
            let count = remaining.len().min(6);
            let mut drawn = remaining[..count].to_vec();
            drawn.sort_by(|&a, &b| nearest_first((distance[[i, a]], a), (distance[[i, b]], b)));
            let picked = drawn[1.min(count - 1)];
            self.mid_near.push([i, picked]);
            remaining.retain(|&j| j != picked);
        }
        let mut further: Vec<_> = (0..n)
            .filter(|&j| j != i && !neighbors.contains(&j))
            .collect();
        further.shuffle(rng);
        self.further
            .extend(further[..fp_count].iter().map(|&j| [i, j]));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// The rows of an `(m, 2)` pair array as `[i, j]` pairs, the layout the
    /// assertions below were written against.
    trait PairList {
        fn list(&self) -> Vec<[usize; 2]>;
    }
    impl PairList for ndarray::Array2<usize> {
        fn list(&self) -> Vec<[usize; 2]> {
            self.rows().into_iter().map(|r| [r[0], r[1]]).collect()
        }
    }
    use ndarray::array;
    use serde_json::Value;

    const HIGHDIM: [&str; 4] = [
        include_str!("../../tests/fixtures/pacmap_highdim/below_99.json"),
        include_str!("../../tests/fixtures/pacmap_highdim/at_100.json"),
        include_str!("../../tests/fixtures/pacmap_highdim/above_101.json"),
        include_str!("../../tests/fixtures/pacmap_highdim/far_above_300.json"),
    ];

    fn splitmix64(x: u64) -> u64 {
        let mut x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }

    /// The fixture generator's integer recipe (tests/fixtures/generate/pacmap_highdim.py).
    fn highdim(fixture: &str) -> (Value, Array2<f64>) {
        let f: Value = serde_json::from_str(fixture).unwrap();
        let r = &f["recipe"];
        let get = |k: &str| usize::try_from(r[k].as_u64().unwrap()).unwrap();
        let (n, d, clusters, latent) = (get("n"), get("d"), get("clusters"), get("latent"));
        let amplitude = r["amplitude"].as_f64().unwrap();
        let seed = r["seed"].as_u64().unwrap();
        let draw = |tag: u64, i: usize, j: usize, m: u64| {
            i64::try_from(splitmix64(seed + (tag << 40) + ((i as u64) << 20) + j as u64) % m)
                .unwrap()
        };
        let loadings = Array2::from_shape_fn((latent, d), |(k, j)| draw(3, k, j, 7) - 3);
        let scores = Array2::from_shape_fn((n, latent), |(i, k)| {
            (draw(1, i % clusters, k, 9) - 4) * 2 + (draw(2, i, k, 3) - 1)
        });
        let signal = scores.dot(&loadings);
        let x = Array2::from_shape_fn((n, d), |(i, j)| {
            signal[[i, j]] as f64 + amplitude * (draw(4, i, j, 2001) - 1000) as f64 / 1000.0
        });
        assert!((x.sum() - f["checksum"].as_f64().unwrap()).abs() < 1e-6);
        (f, x)
    }

    fn table(v: &Value) -> Vec<Vec<f64>> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|row| {
                row.as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap())
                    .collect()
            })
            .collect()
    }

    /// `exact_default_start` holds the reference's PCA start computed with an
    /// exact decomposition on float32-rounded input; columns are up to sign.
    #[test]
    fn pca_start_matches_the_reference_start() {
        for fixture in HIGHDIM {
            let (f, x) = highdim(fixture);
            let reduced = (x.ncols() > SVD_THRESHOLD)
                .then(|| svd_reduce(x.view(), &mut Checkpoints::new(Silent)).unwrap());
            let start = pca_start(x.view(), reduced.as_ref(), 2, &mut Checkpoints::new(Silent))
                .unwrap()
                .unwrap();
            let expected = table(&f["exact_default_start"]);
            for c in 0..2 {
                let sign = if start[[0, c]] * expected[0][c] < 0.0 {
                    -1.0
                } else {
                    1.0
                };
                let scale = expected.iter().map(|r| r[c].abs()).fold(0.0, f64::max);
                let worst = (0..x.nrows())
                    .map(|i| (sign * start[[i, c]] - expected[i][c]).abs())
                    .fold(0.0, f64::max);
                assert!(
                    worst <= 1e-5 * scale,
                    "{} column {c}: {worst} of {scale}",
                    x.ncols()
                );
            }
        }
    }

    /// With the reduction switched off, pairs are those of the unreduced reference.
    #[test]
    fn apply_pca_false_keeps_unreduced_pairs() {
        for fixture in &HIGHDIM[2..] {
            let (f, x) = highdim(fixture);
            let model = Pacmap::new().apply_pca(false).num_iters([1, 0, 0]);
            let model = model.fit(x.view()).unwrap();
            let ours: Vec<Vec<f64>> = model
                .pairs()
                .neighbors()
                .list()
                .chunks(10)
                .map(|c| c.iter().map(|p| p[1] as f64).collect())
                .collect();
            assert_eq!(ours, table(&f["no_pca_neighbors"]));
        }
    }

    /// The wide (n < d) Gram path gives the same scores as TruncatedSvd.
    #[test]
    fn wide_reduction_matches_truncated_svd() {
        let mut rng = ChaCha8Rng::seed_from_u64(5);
        let x = Array2::from_shape_fn((12, 130), |_| rng.random::<f64>());
        let centred = centre_columns(x.view()).unwrap();
        let wide = svd_reduce(x.view(), &mut Checkpoints::new(Silent)).unwrap();
        let exact = TruncatedSvd::new()
            .n_components(12)
            .fit_transform(centred.view())
            .unwrap();
        assert_eq!(wide.dim(), (12, 12));
        // The last axis has a zero singular value after centring.
        for c in 0..11 {
            for i in 0..12 {
                let (a, b) = (wide[[i, c]], exact[[i, c]]);
                assert!((a - b).abs() < 1e-9, "{i} {c}: {a} {b}");
            }
        }
    }

    #[test]
    fn adam_matches_independent_bias_corrected_scalar_fixture() {
        let mut adam = Adam::new((1, 1));
        let mut position = array![[2.0]];
        // Independent scalar recurrence, beta1=.9, beta2=.999, epsilon=1e-7.
        for (g, expected) in [
            (1.5, 1.3000014757264633),
            (-0.3, 0.9422839615438492),
            (0.2, 0.6100780986545803),
        ] {
            adam.step(&mut position, array![[g]].view(), 0.7).unwrap();
            assert!((position[[0, 0]] - expected).abs() < 1e-12);
        }
    }
}

#[cfg(test)]
mod step_tests {
    use super::*;
    /// The rows of an `(m, 2)` pair array as `[i, j]` pairs, the layout the
    /// assertions below were written against.
    trait PairList {
        fn list(&self) -> Vec<[usize; 2]>;
    }
    impl PairList for ndarray::Array2<usize> {
        fn list(&self) -> Vec<[usize; 2]> {
            self.rows().into_iter().map(|r| [r[0], r[1]]).collect()
        }
    }
    use ndarray::array;

    /// Counts worked by hand from pacmap 0.9.1's rules, as `(neighbours,
    /// candidates, mid-near, further)`.
    #[test]
    fn pair_counts_follow_the_reference_rules() {
        assert_eq!(pair_counts(1000, 10, 0.5, 2.0), (10, 60, 5, 20));
        // Ratios round half to even: 2.5 -> 2, 3.5 -> 4.
        assert_eq!(pair_counts(1000, 5, 0.5, 2.0), (5, 55, 2, 10));
        assert_eq!(pair_counts(1000, 7, 0.5, 2.0), (7, 57, 4, 14));
        // 10 + 5 + 9 reaches n = 20, so all three are rebalanced from 20 / 3.5.
        assert_eq!(pair_counts(20, 10, 0.5, 2.0), (5, 19, 2, 11));
        // Rebalancing would leave no neighbour: the clamped counts stay.
        assert_eq!(pair_counts(3, 10, 0.5, 2.0), (2, 2, 2, 0));
    }

    /// With at most seven samples the six-point draw is everyone else, so the
    /// mid-near picks do not depend on the generator: the second closest, then
    /// the second closest of the rest.
    #[test]
    fn sampled_pairs_follow_their_definitions() {
        let at = [0.0_f64, 1.0, 3.0, 7.0, 15.0, 31.0, 63.0];
        let x = Array2::from_shape_fn((7, 1), |(i, _)| at[i]);
        let d = |i: usize, j: usize| (at[i] - at[j]).abs();
        let by_distance = |i: usize| {
            let mut others: Vec<usize> = (0..7).filter(|&j| j != i).collect();
            others.sort_by(|&a, &b| d(i, a).total_cmp(&d(i, b)).then(a.cmp(&b)));
            others
        };
        // Mean distance to the fourth to sixth nearest.
        let sigma: Vec<f64> = (0..7)
            .map(|i| by_distance(i)[3..6].iter().map(|&j| d(i, j)).sum::<f64>() / 3.0)
            .collect();
        for seed in 0..5 {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let pairs = sample_pairs(
                x.view(),
                2,
                1.0,
                0.5,
                &mut rng,
                &mut Checkpoints::new(Silent),
            )
            .unwrap();
            assert_eq!(pairs.neighbors().list().len(), 7 * 2);
            assert_eq!(pairs.mid_near().list().len(), 7 * 2);
            assert_eq!(pairs.further().list().len(), 7);
            for i in 0..7 {
                let mut scaled = by_distance(i);
                scaled.sort_by(|&a, &b| {
                    let score = |j: usize| d(i, j).powi(2) / (sigma[i] * sigma[j]);
                    score(a).total_cmp(&score(b))
                });
                let near: Vec<[usize; 2]> = scaled[..2].iter().map(|&j| [i, j]).collect();
                assert_eq!(
                    pairs.neighbors().list()[2 * i..2 * i + 2],
                    near[..],
                    "sample {i}"
                );
                let order = by_distance(i);
                assert_eq!(
                    pairs.mid_near().list()[2 * i..2 * i + 2],
                    [[i, order[1]], [i, order[2]]],
                    "sample {i}"
                );
                let [from, to] = pairs.further().list()[i];
                assert_eq!(from, i);
                assert!(to != i && !scaled[..2].contains(&to));
            }
        }
    }

    /// Adam with beta (0.9, 0.999), bias correction folded into the rate.
    #[test]
    fn adam_steps_match_the_update_rule() {
        let g = array![[2.0, -0.5, 0.0]];
        let mut position = array![[1.0, 1.0, 1.0]];
        let mut adam = Adam::new(position.dim());
        adam.step(&mut position, g.view(), 0.1).unwrap();
        let first = |g: f64| {
            let rate = 0.1 * 0.001_f64.sqrt() / 0.1;
            rate * (0.1 * g) / ((0.001 * g * g).sqrt() + 1e-7)
        };
        for j in 0..3 {
            let want = 1.0 - first(g[[0, j]]);
            assert!((position[[0, j]] - want).abs() < 1e-12, "{position}");
        }
        assert_eq!(position[[0, 2]], 1.0, "a zero gradient moves nothing");
        let before = position.clone();
        adam.step(&mut position, g.view(), 0.1).unwrap();
        let second = |g: f64| {
            let rate = 0.1 * (1.0 - 0.999_f64 * 0.999).sqrt() / (1.0 - 0.9 * 0.9);
            rate * (0.19 * g) / ((0.001_999 * g * g).sqrt() + 1e-7)
        };
        for j in 0..3 {
            let want = before[[0, j]] - second(g[[0, j]]);
            assert!((position[[0, j]] - want).abs() < 1e-12, "{position}");
        }
    }

    #[test]
    fn adam_reports_a_non_finite_gradient() {
        let mut position = array![[0.0]];
        let mut adam = Adam::new(position.dim());
        let outcome = adam.step(&mut position, array![[f64::INFINITY]].view(), 0.1);
        assert!(matches!(outcome, Err(PacmapError::NumericalOverflow)));
    }
}

impl crate::progress::Interruptible for PacmapError {
    fn interrupted() -> Self {
        Self::Interrupted
    }
}
