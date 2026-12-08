//! Lloyd k-means clustering with k-means++ initialization.
use super::ClusterError;
use super::common::{validate_data, validate_predict};
use crate::Progress;
use crate::pairwise::euclidean_hypot;
use crate::progress::{Checkpoints, Inner, Observe, Phase, Restart, Silent, Total, Watch, settle};
use ndarray::{Array1, Array2, ArrayView2};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::ops::ControlFlow;

/// Lloyd k-means with deterministic greedy k-means++ initialization.
///
/// Seeding follows scikit-learn's: each centre after the first is the best of
/// `2 + floor(ln k)` candidates drawn with probability proportional to the
/// squared distance to the nearest centre so far, the best being the one that
/// leaves the lowest potential. One start is therefore much less likely to
/// split a group than plain k-means++ (since 0.4.1; on the playground's five
/// 10-D blobs, 6 of 400 single starts missed the groups, against 76 with plain
/// k-means++). Results for a seed differ from scikit-learn's, whose random
/// stream differs.
///
/// Empty clusters are relocated to the farthest point whose cluster has another
/// member. Duplicate data may leave fewer distinct populated clusters than requested.
///
/// [`init_centers`](Self::init_centers) replaces k-means++ seeding with fixed
/// starting centres; a fit then runs Lloyd iterations exactly once and ignores
/// `n_init`, because every restart would be identical.
#[derive(Clone, Debug)]
pub struct KMeans {
    n_clusters: usize,
    n_init: usize,
    init_centers: Option<Array2<f64>>,
    max_iter: usize,
    tol: f64,
    random_state: u64,
}

/// A fitted k-means clustering, returned by [`KMeans::fit`]: the centres,
/// training labels, inertia and iteration count, with
/// [`predict`](Self::predict) and [`transform`](Self::transform) for new
/// samples.
#[derive(Clone, Debug)]
pub struct KMeansModel {
    labels: Array1<i32>,
    centers: Array2<f64>,
    inertia: f64,
    n_iter: usize,
    stopped_early: bool,
}

/// How a k-means fit runs: on its own, or as another fit's initialisation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Role {
    /// Report each run as a restart; a stop returns the best valid run.
    Fit,
    /// Inside a Gaussian mixture's restart: report under the caller's
    /// restart, as `Initialization`, and pass a stop up instead of returning
    /// a model, so the caller's own stop rule applies.
    Nested,
}

/// The data in the normalized coordinates the restarts run in.
#[derive(Debug)]
struct Normalized {
    /// `(data - origin) / scale`.
    x: Array2<f64>,
    origin: Array1<f64>,
    scale: f64,
    /// Convergence threshold on the summed squared centre movement.
    threshold: f64,
    /// `init_centers` in the same coordinates.
    fixed: Option<Array2<f64>>,
}
impl Default for KMeans {
    fn default() -> Self {
        Self {
            n_clusters: 8,
            n_init: 10,
            init_centers: None,
            max_iter: 300,
            tol: 1e-4,
            random_state: 42,
        }
    }
}
impl KMeans {
    /// Create a k-means estimator with the default parameters.
    pub fn new() -> Self {
        Self::default()
    }
    /// Number of clusters (default 8). Must be between 1 and the number of
    /// samples.
    #[must_use]
    pub fn n_clusters(mut self, value: usize) -> Self {
        self.n_clusters = value;
        self
    }
    /// Number of k-means++ restarts (default 10); the run with the lowest
    /// inertia is kept. Must be positive.
    #[must_use]
    pub fn n_init(mut self, value: usize) -> Self {
        self.n_init = value;
        self
    }
    /// Start Lloyd iterations from fixed centres instead of k-means++ seeding.
    ///
    /// `centers` must have shape `(n_clusters, n_features)` and finite entries;
    /// [`fit`](Self::fit) returns [`ClusterError::InvalidParameter`] otherwise.
    /// With fixed centres a fit performs exactly one run: `n_init` must still be
    /// positive but is otherwise ignored, and `random_state` is unused. This
    /// matches scikit-learn, which runs an explicit `init` array once (warning
    /// when `n_init > 1`).
    #[must_use]
    pub fn init_centers(mut self, centers: Array2<f64>) -> Self {
        self.init_centers = Some(centers);
        self
    }
    /// Maximum number of Lloyd iterations per run (default 300). Must be
    /// positive.
    #[must_use]
    pub fn max_iter(mut self, value: usize) -> Self {
        self.max_iter = value;
        self
    }
    /// Convergence tolerance (default 1e-4). A run stops when the summed
    /// squared movement of the centres is at most `tol` times the mean
    /// per-feature variance of the data. Must be finite and non-negative.
    #[must_use]
    pub fn tol(mut self, value: f64) -> Self {
        self.tol = value;
        self
    }
    /// Seed for k-means++ initialization (default 42).
    #[must_use]
    pub fn random_state(mut self, value: u64) -> Self {
        self.random_state = value;
        self
    }
    /// Fit the centres to `data`, keeping the run with the lowest inertia.
    pub fn fit(&self, data: ArrayView2<'_, f64>) -> Result<KMeansModel, ClusterError> {
        settle(self.fit_observed(data, &mut Checkpoints::new(Silent), Role::Fit))
    }

    /// [`fit`](Self::fit), calling `observer` with [`Progress`] at each
    /// checkpoint. Each run (`Progress::restart`, `of` = `n_init`, or 1 with
    /// [`init_centers`](Self::init_centers)) reports an `Initialization`
    /// segment for its k-means++ seeding, then an `Optimization` segment of
    /// Lloyd iterations, at most `max_iter`.
    ///
    /// If the observer returns `ControlFlow::Break(())`, the fit returns the
    /// run with the lowest inertia among the runs that finished and the
    /// current run at its last completed Lloyd iteration (an earlier run wins
    /// a tie), with [`stopped_early`](KMeansModel::stopped_early) true and
    /// [`n_iter`](KMeansModel::n_iter) describing that run. With no completed
    /// iteration in any run, it returns [`ClusterError::Interrupted`]. With a
    /// single run, a stop after `k` iterations gives the model of a fit with
    /// `max_iter = k`. With an observer that always continues, the result is
    /// bit-identical to `fit`.
    ///
    /// [`Progress`]: crate::Progress
    pub fn fit_with<F>(
        &self,
        data: ArrayView2<'_, f64>,
        observer: F,
    ) -> Result<KMeansModel, ClusterError>
    where
        F: FnMut(&Progress) -> ControlFlow<()>,
    {
        settle(self.fit_observed(data, &mut Checkpoints::new(Watch(observer)), Role::Fit))
    }

    /// [`fit_predict`](Self::fit_predict) with an observer, as
    /// [`fit_with`](Self::fit_with). The model is discarded, and with it
    /// [`stopped_early`](KMeansModel::stopped_early); use `fit_with` to read it.
    pub fn fit_predict_with<F>(
        &self,
        data: ArrayView2<'_, f64>,
        observer: F,
    ) -> Result<Array1<i32>, ClusterError>
    where
        F: FnMut(&Progress) -> ControlFlow<()>,
    {
        Ok(self.fit_with(data, observer)?.into_labels())
    }

    pub(crate) fn fit_observed<O: Observe>(
        &self,
        data: ArrayView2<'_, f64>,
        checkpoints: &mut Checkpoints<O>,
        role: Role,
    ) -> Result<KMeansModel, Inner<ClusterError>> {
        let normalized = self.prepare(data)?;
        let (centers, iterations, stopped_early) = self.restarts(&normalized, checkpoints, role)?;
        let Normalized { origin, scale, .. } = normalized;
        let mut centers = centers.mapv(|v| v * scale);
        for mut row in centers.rows_mut() {
            row += &origin;
        }
        if !centers.iter().all(|v| v.is_finite()) {
            return Err(Inner::Failed(ClusterError::NumericalOverflow));
        }
        // Recompute in original coordinates: rounding restored centers can change
        // assignments, especially near the precision limit of a large offset.
        let distances = distances_to(data, &centers)?;
        let labels = nearest(&distances);
        let mut inertia = 0.;
        for (i, &c) in labels.iter().enumerate() {
            inertia += distances[[i, usize::try_from(c).expect("labels are nonnegative")]].powi(2);
        }
        if !inertia.is_finite() {
            return Err(Inner::Failed(ClusterError::NumericalOverflow));
        }
        Ok(KMeansModel {
            labels,
            centers,
            inertia,
            n_iter: iterations,
            stopped_early,
        })
    }
    /// Validate and move the data (and any fixed centres) into normalized
    /// coordinates: everything before the restarts.
    fn prepare(&self, data: ArrayView2<'_, f64>) -> Result<Normalized, ClusterError> {
        validate_data(data)?;
        if self.n_clusters == 0
            || self.n_clusters > data.nrows()
            || self.n_clusters > i32::MAX as usize
        {
            return Err(ClusterError::InvalidParameter(
                "n_clusters must be between 1 and n_samples",
            ));
        }
        if self.n_init == 0 || self.max_iter == 0 {
            return Err(ClusterError::InvalidParameter(
                "n_init and max_iter must be positive",
            ));
        }
        if !self.tol.is_finite() || self.tol < 0. {
            return Err(ClusterError::InvalidParameter(
                "tol must be finite and nonnegative",
            ));
        }
        if let Some(centers) = &self.init_centers {
            if centers.dim() != (self.n_clusters, data.ncols()) {
                return Err(ClusterError::InvalidParameter(
                    "init_centers must have shape (n_clusters, n_features)",
                ));
            }
            if centers.iter().any(|v| !v.is_finite()) {
                return Err(ClusterError::InvalidParameter(
                    "init_centers must be finite",
                ));
            }
        }
        // Normalizing before squaring keeps D-squared sampling valid at tiny and
        // enormous scales, and avoids overflow when averaging large constants.
        let mut origin = data.row(0).to_owned();
        let mut centered = data.to_owned();
        for mut row in centered.rows_mut() {
            row -= &origin;
        }
        if centered.iter().any(|v| !v.is_finite()) {
            // Opposite extremes can overflow subtraction, while division first
            // remains meaningful. Restore a zero origin for this rare case.
            origin.fill(0.);
            centered.assign(&data);
        }
        let scale = centered.iter().fold(0f64, |a, &v| a.max(v.abs()));
        let scale = if scale == 0. { 1. } else { scale };
        let x = centered.mapv(|v| v / scale);
        let n = x.nrows();
        let d = x.ncols();
        let mut variance = 0.;
        for j in 0..d {
            let mean = x.column(j).sum() / n as f64;
            variance += x.column(j).iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64;
        }
        let threshold = self.tol * (variance / d as f64);
        // Fixed centres move into the same normalized coordinates as the data.
        let fixed = match &self.init_centers {
            Some(centers) => {
                let mut c = centers.clone();
                for mut row in c.rows_mut() {
                    row -= &origin;
                }
                c.mapv_inplace(|v| v / scale);
                if c.iter().any(|v| !v.is_finite()) {
                    return Err(ClusterError::NumericalOverflow);
                }
                Some(c)
            }
            None => None,
        };
        Ok(Normalized {
            x,
            origin,
            scale,
            threshold,
            fixed,
        })
    }
    /// The k-means++ restarts (or the one run from fixed centres) in
    /// normalized coordinates; returns the centres and iteration count of the
    /// run with the lowest inertia, and whether a stop cut the fit short.
    ///
    /// A run is a valid candidate once one Lloyd iteration has completed. On a
    /// stop, [`Role::Fit`] returns the best valid candidate (or `Halt` if there
    /// is none) and [`Role::Nested`] returns `Halt`.
    fn restarts<O: Observe>(
        &self,
        normalized: &Normalized,
        checkpoints: &mut Checkpoints<O>,
        role: Role,
    ) -> Result<(Array2<f64>, usize, bool), Inner<ClusterError>> {
        let Normalized {
            x,
            threshold,
            fixed,
            ..
        } = normalized;
        let threshold = *threshold;
        let runs = if fixed.is_some() { 1 } else { self.n_init };
        let mut rng = ChaCha8Rng::seed_from_u64(self.random_state);
        let mut best: Option<(Array2<f64>, f64, usize)> = None;
        let loop_phase = match role {
            Role::Fit => Phase::Optimization,
            Role::Nested => Phase::Initialization,
        };
        let mut stopped = false;
        for run in 0..runs {
            if role == Role::Fit {
                checkpoints.set_restart(Some(Restart {
                    index: run,
                    of: runs,
                }));
            }
            // Seeding is one unit; a stop in it leaves this run without a
            // candidate.
            let seeded = checkpoints
                .enter(Phase::Initialization, Total::Exact(1))
                .and_then(|()| {
                    let centers = match &fixed {
                        Some(c) => c.clone(),
                        None => initialize(x, self.n_clusters, &mut rng),
                    };
                    checkpoints.step().map(|()| centers)
                })
                .and_then(|centers| {
                    checkpoints
                        .enter(loop_phase, Total::AtMost(self.max_iter))
                        .map(|()| centers)
                });
            let Ok(mut centers) = seeded else {
                stopped = true;
                break;
            };
            let mut iterations = 0;
            for iteration in 0..self.max_iter {
                let next = lloyd_step(x, &centers);
                let shift = (&next - &centers).iter().map(|v| v * v).sum::<f64>();
                centers = next;
                iterations = iteration + 1;
                // The convergence test comes before the checkpoint, so a stop
                // on the converging iteration keeps a converged run.
                let converged = shift <= threshold;
                if checkpoints.step().is_err() {
                    stopped = true;
                    break;
                }
                if converged {
                    break;
                }
            }
            // A nested fit hands a stop straight to its caller, so the
            // stopped run's assignment and objective are not computed.
            if stopped && role == Role::Nested {
                return Err(Inner::Halt);
            }
            let (_, distances) = assign(x, &centers);
            let objective = distances.iter().sum::<f64>();
            if best.as_ref().is_none_or(|b| objective < b.1) {
                best = Some((centers, objective, iterations));
            }
            if stopped {
                break;
            }
        }
        if role == Role::Fit {
            checkpoints.set_restart(None);
        }
        // A nested stop during seeding leaves the loop here.
        if stopped && role == Role::Nested {
            return Err(Inner::Halt);
        }
        let Some((centers, _, iterations)) = best else {
            // Only a stop can leave no candidate: n_init is positive.
            return Err(Inner::Halt);
        };
        Ok((centers, iterations, stopped))
    }
    /// Fit to `data` and return the cluster index of each sample:
    /// [`fit`](Self::fit) followed by [`KMeansModel::into_labels`].
    pub fn fit_predict(&self, data: ArrayView2<'_, f64>) -> Result<Array1<i32>, ClusterError> {
        Ok(self.fit(data)?.into_labels())
    }
}

impl KMeansModel {
    /// Cluster index of each training sample, in `0..n_clusters`.
    pub fn labels(&self) -> &Array1<i32> {
        &self.labels
    }
    /// Cluster centres, shape `(n_clusters, n_features)`.
    pub fn cluster_centers(&self) -> &Array2<f64> {
        &self.centers
    }
    /// Sum of squared Euclidean distances from each training sample to its
    /// nearest centre.
    pub fn inertia(&self) -> f64 {
        self.inertia
    }
    /// Number of Lloyd iterations in the kept run.
    pub fn n_iter(&self) -> usize {
        self.n_iter
    }
    /// Whether an observer stopped the fit (see [`KMeans::fit_with`]). The
    /// model is then the best valid run so far; [`n_iter`](Self::n_iter)
    /// describes that run.
    pub fn stopped_early(&self) -> bool {
        self.stopped_early
    }
    /// The training labels, consuming the model.
    pub fn into_labels(self) -> Array1<i32> {
        self.labels
    }
    /// Euclidean distance from each sample to each centre, shape
    /// `(n_samples, n_clusters)`.
    pub fn transform(&self, data: ArrayView2<'_, f64>) -> Result<Array2<f64>, ClusterError> {
        validate_predict(data, self.centers.ncols())?;
        distances_to(data, &self.centers)
    }
    /// Index of the nearest centre for each sample.
    pub fn predict(&self, data: ArrayView2<'_, f64>) -> Result<Array1<i32>, ClusterError> {
        Ok(nearest(&self.transform(data)?))
    }
}
/// One Lloyd iteration in normalized coordinates: assign each sample to its
/// nearest centre, move a sample into each empty cluster (the farthest one
/// whose cluster has another member), and return the new cluster means.
/// A cluster left empty keeps its centre.
fn lloyd_step(x: &Array2<f64>, centers: &Array2<f64>) -> Array2<f64> {
    let (n, d) = x.dim();
    let k = centers.nrows();
    let (mut labels, distances) = assign(x, centers);
    let mut counts = vec![0usize; k];
    for &label in &labels {
        counts[label] += 1;
    }
    // Relocation changes assignments before recomputing means, so no
    // donor center retains the contribution of a moved point.
    for empty in 0..k {
        if counts[empty] != 0 {
            continue;
        }
        let candidate = (0..n).filter(|&i| counts[labels[i]] > 1).max_by(|&a, &b| {
            distances[a]
                .total_cmp(&distances[b])
                .then_with(|| b.cmp(&a))
        });
        if let Some(i) = candidate {
            counts[labels[i]] -= 1;
            labels[i] = empty;
            counts[empty] = 1;
        }
    }
    let mut next = Array2::zeros((k, d));
    for i in 0..n {
        let c = labels[i];
        for j in 0..d {
            next[[c, j]] += x[[i, j]] / counts[c] as f64;
        }
    }
    for (c, &count) in counts.iter().enumerate() {
        if count == 0 {
            next.row_mut(c).assign(&centers.row(c));
        }
    }
    next
}
/// Greedy k-means++ seeding, as scikit-learn's `_kmeans_plusplus`: the first
/// centre is a uniformly drawn sample; each later one is the best of
/// `2 + floor(ln k)` candidates drawn with probability proportional to the
/// squared distance to the nearest centre so far, the best being the one that
/// leaves the lowest potential (sum of those squared distances), the first on
/// a tie. When every sample already coincides with a centre, the next centre is
/// sample `c % n` and nothing is drawn.
fn initialize(x: &Array2<f64>, k: usize, rng: &mut ChaCha8Rng) -> Array2<f64> {
    let n = x.nrows();
    let mut centers = Array2::zeros((k, x.ncols()));
    let first = rng.random_range(0..n);
    centers.row_mut(0).assign(&x.row(first));
    let mut distances = squared_distances_to(x, first);
    let trials = local_trials(k);
    for c in 1..k {
        let total = distances.iter().sum::<f64>();
        // Unlike scikit-learn, which still draws its candidates here: every
        // sample coincides with a centre, so any choice gives a location
        // already chosen. Kept from 0.4.0, deterministic and draw-free.
        if total == 0. {
            centers.row_mut(c).assign(&x.row(c % n));
            continue;
        }
        let mut best: Option<(usize, Vec<f64>, f64)> = None;
        for _ in 0..trials {
            let candidate = squared_distance_draw(&distances, rng.random::<f64>() * total);
            let closest: Vec<f64> = squared_distances_to(x, candidate)
                .into_iter()
                .zip(&distances)
                .map(|(to_candidate, &nearest)| nearest.min(to_candidate))
                .collect();
            let potential = closest.iter().sum::<f64>();
            if best.as_ref().is_none_or(|(_, _, p)| potential < *p) {
                best = Some((candidate, closest, potential));
            }
        }
        let (index, closest, _) = best.expect("at least two trials");
        centers.row_mut(c).assign(&x.row(index));
        distances = closest;
    }
    centers
}

/// Candidates per centre in greedy k-means++: `2 + floor(ln k)`, as
/// scikit-learn's default `n_local_trials`.
fn local_trials(k: usize) -> usize {
    // floor(ln k), as the largest m with e^m <= k (e^m is never an integer).
    let mut m = 0_u32;
    while f64::from(m + 1).exp() <= k as f64 {
        m += 1;
    }
    2 + m as usize
}

/// The sample whose cumulative squared distance first exceeds `target`
/// (the last sample if rounding leaves `target` beyond the sum).
///
/// Strictly exceeds: NumPy's `searchsorted`, which scikit-learn uses, takes
/// the first cumulative value at or above the target, so at a target on a
/// boundary the two choose neighbouring samples. Strict comparison never
/// chooses a sample of weight 0 (one already a centre): with weights 0, 1, 1
/// and target 0, `searchsorted` chooses sample 0. Either way each sample is
/// drawn with probability proportional to its weight.
fn squared_distance_draw(distances: &[f64], target: f64) -> usize {
    let mut cumulative = 0.;
    for (i, &distance) in distances.iter().enumerate() {
        cumulative += distance;
        if cumulative > target {
            return i;
        }
    }
    distances.len() - 1
}

/// Squared Euclidean distance from every sample to sample `index`.
fn squared_distances_to(x: &Array2<f64>, index: usize) -> Vec<f64> {
    let center = x.row(index);
    x.rows()
        .into_iter()
        .map(|row| {
            row.iter()
                .zip(center)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
        })
        .collect()
}
fn assign(x: &Array2<f64>, centers: &Array2<f64>) -> (Vec<usize>, Vec<f64>) {
    let mut labels = Vec::with_capacity(x.nrows());
    let mut distances = Vec::with_capacity(x.nrows());
    for row in x.rows() {
        let mut best = 0;
        let mut distance = f64::INFINITY;
        for (j, center) in centers.rows().into_iter().enumerate() {
            let candidate = row
                .iter()
                .zip(center)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>();
            if candidate < distance {
                best = j;
                distance = candidate;
            }
        }
        labels.push(best);
        distances.push(distance);
    }
    (labels, distances)
}
fn distances_to(
    x: ArrayView2<'_, f64>,
    centers: &Array2<f64>,
) -> Result<Array2<f64>, ClusterError> {
    let mut output = Array2::zeros((x.nrows(), centers.nrows()));
    for i in 0..x.nrows() {
        for c in 0..centers.nrows() {
            let distance = euclidean_hypot(x.row(i), centers.row(c));
            if !distance.is_finite() {
                return Err(ClusterError::NumericalOverflow);
            }
            output[[i, c]] = distance;
        }
    }
    Ok(output)
}
fn nearest(distances: &Array2<f64>) -> Array1<i32> {
    Array1::from_iter(distances.rows().into_iter().map(|row| {
        let mut best = 0;
        for c in 1..row.len() {
            if row[c] < row[best] {
                best = c;
            }
        }
        i32::try_from(best).expect("cluster count fits i32")
    }))
}

#[cfg(test)]
mod step_tests {
    use super::*;
    use ndarray::array;

    fn line() -> Array2<f64> {
        array![[0.0], [1.0], [10.0], [11.0]]
    }

    #[test]
    fn one_lloyd_step_assigns_then_averages() {
        let next = lloyd_step(&line(), &array![[0.0], [1.0]]);
        assert_eq!(next[[0, 0]], 0.0);
        assert!((next[[1, 0]] - 22.0 / 3.0).abs() < 1e-14);
    }

    /// Every sample is nearest the first centre; the farthest one moves into the
    /// empty cluster and leaves the donor's mean.
    #[test]
    fn an_empty_cluster_takes_the_farthest_sample() {
        let next = lloyd_step(&line(), &array![[0.0], [100.0]]);
        assert!((next[[0, 0]] - 11.0 / 3.0).abs() < 1e-14);
        assert_eq!(next[[1, 0]], 11.0);
    }

    #[test]
    fn a_cluster_with_no_possible_donor_keeps_its_centre() {
        let next = lloyd_step(&array![[2.0]], &array![[0.0], [9.0]]);
        assert_eq!(next, array![[2.0], [9.0]]);
    }

    /// A sample already chosen has zero weight, so with one distinct sample
    /// besides the duplicates both locations are always chosen.
    #[test]
    fn seeding_never_repeats_a_location_while_another_remains() {
        let x = array![[0.0], [0.0], [0.0], [5.0]];
        for seed in 0..100 {
            let mut c = initialize(&x, 2, &mut ChaCha8Rng::seed_from_u64(seed))
                .column(0)
                .to_vec();
            c.sort_by(f64::total_cmp);
            assert_eq!(c, [0.0, 5.0], "seed {seed}");
        }
    }

    /// The squared-distance draw on weights 1, 4 and 5: each sample is drawn
    /// with probability proportional to its weight (0.1, 0.4 and 0.5), and a
    /// sample of weight 0 never.
    #[test]
    fn draws_follow_squared_distance_weights() {
        let weights = [1.0, 4.0, 0.0, 5.0];
        let draws = 10_000_u32;
        let mut seen = [0_u32; 4];
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        for _ in 0..draws {
            seen[squared_distance_draw(&weights, rng.random::<f64>() * 10.0)] += 1;
        }
        assert_eq!(seen[2], 0);
        for (i, p) in [(0, 0.1), (1, 0.4), (3, 0.5)] {
            let got = f64::from(seen[i]) / f64::from(draws);
            assert!((got - p).abs() < 0.02, "{i}: {got} against {p}");
        }
    }

    /// Greedy k-means++ on 0, 1, 3 with two centres: 2 + floor(ln 2) = 2
    /// candidates, the one leaving the lower potential kept, the first on a
    /// tie. A first centre at 0 keeps 3 unless both draws give 1 (0.01); at 1
    /// it keeps 3 unless both give 0 (0.04); at 3 both candidates leave
    /// potential 1, so the first draw decides (0 with 9/13). The unordered pairs
    /// {0,1}, {0,3} and {1,3} therefore have probabilities (0.01 + 0.04) / 3,
    /// (0.99 + 9/13) / 3 and (0.96 + 4/13) / 3. The bound is four standard
    /// errors or more for these fixed seeds.
    #[test]
    fn greedy_seeding_keeps_the_candidate_with_the_lowest_potential() {
        let x = array![[0.0], [1.0], [3.0]];
        let draws = 5000_u32;
        let mut seen = [0_u32; 3];
        for seed in 0..draws {
            let c = initialize(&x, 2, &mut ChaCha8Rng::seed_from_u64(u64::from(seed)));
            let sum = c[[0, 0]] + c[[1, 0]];
            let which = [1.0, 3.0, 4.0]
                .iter()
                .position(|&s| s == sum)
                .expect("two distinct samples");
            seen[which] += 1;
        }
        let want = [
            (0.01 + 0.04) / 3.0,
            (0.99 + 9.0 / 13.0) / 3.0,
            (0.96 + 4.0 / 13.0) / 3.0,
        ];
        for (count, p) in seen.into_iter().zip(want) {
            let got = f64::from(count) / f64::from(draws);
            assert!((got - p).abs() < 0.03, "{got} against {p}");
        }
    }

    #[test]
    fn local_trials_follow_scikit_learn() {
        let got: Vec<usize> = [1, 2, 3, 5, 8, 20].into_iter().map(local_trials).collect();
        assert_eq!(got, [2, 2, 3, 3, 4, 4]);
    }
}
