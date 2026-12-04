//! Lloyd k-means clustering with k-means++ initialization.
use super::ClusterError;
use super::common::{validate_data, validate_predict};
use crate::pairwise::euclidean_hypot;
use ndarray::{Array1, Array2, ArrayView2};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Lloyd k-means with deterministic D-squared (k-means++) initialization.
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
        let normalized = self.prepare(data)?;
        let (centers, iterations) = self.restarts(&normalized);
        let Normalized { origin, scale, .. } = normalized;
        let mut centers = centers.mapv(|v| v * scale);
        for mut row in centers.rows_mut() {
            row += &origin;
        }
        if !centers.iter().all(|v| v.is_finite()) {
            return Err(ClusterError::NumericalOverflow);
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
            return Err(ClusterError::NumericalOverflow);
        }
        Ok(KMeansModel {
            labels,
            centers,
            inertia,
            n_iter: iterations,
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
    /// run with the lowest inertia.
    fn restarts(&self, normalized: &Normalized) -> (Array2<f64>, usize) {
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
        for _ in 0..runs {
            let mut centers = match &fixed {
                Some(c) => c.clone(),
                None => initialize(x, self.n_clusters, &mut rng),
            };
            let mut iterations = 0;
            for iteration in 0..self.max_iter {
                let next = lloyd_step(x, &centers);
                let shift = (&next - &centers).iter().map(|v| v * v).sum::<f64>();
                centers = next;
                iterations = iteration + 1;
                if shift <= threshold {
                    break;
                }
            }
            let (_, distances) = assign(x, &centers);
            let objective = distances.iter().sum::<f64>();
            if best.as_ref().is_none_or(|b| objective < b.1) {
                best = Some((centers, objective, iterations));
            }
        }
        let (centers, _, iterations) = best.expect("positive n_init validated");
        (centers, iterations)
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
fn initialize(x: &Array2<f64>, k: usize, rng: &mut ChaCha8Rng) -> Array2<f64> {
    let mut centers = Array2::zeros((k, x.ncols()));
    centers
        .row_mut(0)
        .assign(&x.row(rng.random_range(0..x.nrows())));
    let mut distances = vec![f64::INFINITY; x.nrows()];
    for c in 1..k {
        for (i, nearest_distance) in distances.iter_mut().enumerate() {
            let distance = x
                .row(i)
                .iter()
                .zip(centers.row(c - 1))
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>();
            *nearest_distance = nearest_distance.min(distance);
        }
        let total = distances.iter().sum::<f64>();
        let index = if total == 0. {
            c % x.nrows()
        } else {
            let target = rng.random::<f64>() * total;
            let mut cumulative = 0.;
            let mut chosen = x.nrows() - 1;
            for (i, &distance) in distances.iter().enumerate() {
                cumulative += distance;
                if cumulative > target {
                    chosen = i;
                    break;
                }
            }
            chosen
        };
        centers.row_mut(c).assign(&x.row(index));
    }
    centers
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

    /// k-means++ on 0, 1, 3 (Arthur & Vassilvitskii 2007): a uniform first
    /// centre, then squared-distance weights, give the unordered pairs {0,1},
    /// {0,3} and {1,3} probabilities 0.100, 0.531 and 0.369. The bound is four
    /// standard errors or more for these fixed seeds.
    #[test]
    fn seeding_frequencies_follow_squared_distance_weighting() {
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
            (0.1 + 0.2) / 3.0,
            (0.9 + 9.0 / 13.0) / 3.0,
            (0.8 + 4.0 / 13.0) / 3.0,
        ];
        for (count, p) in seen.into_iter().zip(want) {
            let got = f64::from(count) / f64::from(draws);
            assert!((got - p).abs() < 0.03, "{got} against {p}");
        }
    }
}
