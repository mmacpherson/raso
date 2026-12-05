use ndarray::{Array1, ArrayView2};

use super::condensed_tree::build_condensed_tree;
use super::core_distance::{core_distances, pairwise_distances};
use super::distance::DistanceMetric;
use super::error::HdbscanError;
use super::extraction::{ClusterSelectionMethod, extract_clusters};
use super::membership::membership_probabilities;
use super::mst::minimum_spanning_tree;
use crate::Progress;
use crate::progress::{Checkpoints, Observe, Phase, Silent, Total, Watch};
use std::ops::ControlFlow;

/// A fitted HDBSCAN clustering, returned by [`Hdbscan::fit`]: the labels,
/// membership probabilities and cluster persistence.
#[derive(Debug, Clone)]
pub struct HdbscanModel {
    labels: Array1<i32>,
    probabilities: Array1<f64>,
    cluster_persistence: Array1<f64>,
}

impl HdbscanModel {
    /// Cluster label per sample. -1 = noise.
    pub fn labels(&self) -> &Array1<i32> {
        &self.labels
    }

    /// Membership strength per sample. 0.0 for noise.
    pub fn probabilities(&self) -> &Array1<f64> {
        &self.probabilities
    }

    /// Stability score per cluster (indexed by cluster label), normalised
    /// as in hdbscan 0.8.44: `stability / (cluster size * max lambda)`.
    ///
    /// For a cluster promoted by `cluster_selection_epsilon`, raso reports
    /// that cluster's own stability. Under EOM, hdbscan 0.8.44 instead
    /// reports the propagated sum of its children's stabilities, so the two
    /// differ for such clusters; labels and probabilities are unaffected.
    pub fn cluster_persistence(&self) -> &Array1<f64> {
        &self.cluster_persistence
    }

    /// The cluster labels, consuming the model.
    pub fn into_labels(self) -> Array1<i32> {
        self.labels
    }
}

/// HDBSCAN clusterer. Builder pattern — set parameters, then call `fit`.
///
/// # Ties
///
/// When mutual-reachability distances are exactly tied, the minimum
/// spanning tree takes edges in raso's deterministic Prim insertion order,
/// which can differ from the Python `hdbscan` package's order and so give
/// different clusters on tied data.
///
/// Both raso and `hdbscan` 0.8.44 also depart from the HDBSCAN* definition
/// on tied levels: the definition removes all equal-weight edges at a level
/// together, whereas both remove them one at a time. Results on data with
/// exactly tied distances therefore depend on input row order, and both
/// can place in a cluster a few points that the definition would leave as
/// noise (never the reverse). raso keeps this behaviour deliberately.
///
/// # Differences from hdbscan
///
/// Measured against `hdbscan` 0.8.44 on identical condensed trees; each is
/// kept deliberately.
///
/// - **Tie order.** Exactly tied distances are resolved in raso's Prim
///   insertion order (see Ties above).
/// - **EOM near-ties.** An exact stability tie keeps the parent, as in both.
///   Stabilities are summed in `f64`; `hdbscan` sums in `float32`, so a near
///   tie that rounding makes exact there (children ahead by about `1e-9`
///   relative) keeps the parent in `hdbscan` and selects the children here.
/// - **Leaf selection with `allow_single_cluster` and no child clusters.**
///   raso returns the single root cluster; `hdbscan` labels every point noise.
/// - **Fewer points than `min_cluster_size`** (EOM, `allow_single_cluster`):
///   raso labels every point noise; `hdbscan` returns one cluster.
/// - **`cluster_selection_epsilon` exactly equal to a birth distance.** raso
///   stops merging at a cluster born exactly at epsilon; `hdbscan` merges past
///   it into its parent.
/// - **Persistence.** `cluster_persistence` is clamped to `[0, 1]` and is 0.0
///   for a cluster left with no points; `hdbscan` can report values above 1
///   and reports 1.0 for an empty cluster. For a cluster promoted by
///   `cluster_selection_epsilon` it is the cluster's own stability, where
///   `hdbscan` under EOM reports its children's propagated stability.
#[derive(Debug, Clone)]
pub struct Hdbscan {
    min_cluster_size: usize,
    min_samples: Option<usize>,
    metric: DistanceMetric,
    cluster_selection_epsilon: f64,
    cluster_selection_method: ClusterSelectionMethod,
    allow_single_cluster: bool,
}

impl Default for Hdbscan {
    fn default() -> Self {
        Self::new()
    }
}

impl Hdbscan {
    /// Create an HDBSCAN clusterer with the default parameters.
    pub fn new() -> Self {
        Self {
            min_cluster_size: 5,
            min_samples: None,
            metric: DistanceMetric::Euclidean,
            cluster_selection_epsilon: 0.0,
            cluster_selection_method: ClusterSelectionMethod::Eom,
            allow_single_cluster: false,
        }
    }

    /// Minimum number of points in a cluster (default 5). Must be at least
    /// 2.
    #[must_use]
    pub fn min_cluster_size(mut self, n: usize) -> Self {
        self.min_cluster_size = n;
        self
    }

    /// Core distance is the distance to the `min_samples`-th nearest
    /// neighbour **excluding the point itself** (default: `min_cluster_size`),
    /// as in the Python `hdbscan` package. scikit-learn's `HDBSCAN` counts the
    /// point itself, so its `min_samples` equals raso's plus one.
    ///
    /// An explicit value must be less than `n_samples` (at most
    /// `n_samples - 1` other points exist); [`fit`](Self::fit) returns
    /// [`HdbscanError::MinSamplesTooLarge`] otherwise, where `hdbscan` would
    /// clamp it. When `min_samples` is not set, the default
    /// `min_cluster_size` is clamped to `n_samples - 1`, so data with fewer
    /// points than `min_cluster_size` still fits (as all noise).
    #[must_use]
    pub fn min_samples(mut self, n: usize) -> Self {
        self.min_samples = Some(n);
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

    /// Distance threshold for merging selected clusters (default 0.0, no
    /// merging): selected sibling clusters born at a distance strictly below
    /// `eps` are replaced by their parent, repeatedly, never merging into the
    /// root unless `allow_single_cluster` is set; a cluster born exactly at
    /// `eps` is kept. Must be finite and non-negative. See "Differences from
    /// hdbscan" on [`Hdbscan`] for how this and the persistence of a promoted
    /// cluster differ from `hdbscan`'s `cluster_selection_epsilon`.
    #[must_use]
    pub fn cluster_selection_epsilon(mut self, eps: f64) -> Self {
        self.cluster_selection_epsilon = eps;
        self
    }

    /// How clusters are selected from the condensed tree (default
    /// [`ClusterSelectionMethod::Eom`]).
    #[must_use]
    pub fn cluster_selection_method(mut self, m: ClusterSelectionMethod) -> Self {
        self.cluster_selection_method = m;
        self
    }

    /// Allow the root of the condensed tree to be selected, so the result can
    /// be a single cluster (default false).
    #[must_use]
    pub fn allow_single_cluster(mut self, b: bool) -> Self {
        self.allow_single_cluster = b;
        self
    }

    /// The effective min_samples: explicit value, or falls back to min_cluster_size.
    fn effective_min_samples(&self) -> usize {
        self.min_samples.unwrap_or(self.min_cluster_size)
    }

    /// Cluster `data` and return the labels, membership probabilities and
    /// cluster persistence.
    pub fn fit(&self, data: ArrayView2<'_, f64>) -> Result<HdbscanModel, HdbscanError> {
        self.fit_observed(data, &mut Checkpoints::new(Silent))
    }

    /// [`fit`](Self::fit), calling `observer` with [`Progress`] at
    /// each checkpoint: a `Neighbors` segment for the distances in blocks of rows, then a `Tree` segment (spanning tree, condensed tree and extraction) with no units.
    ///
    /// If the observer returns `ControlFlow::Break(())`, the fit stops at that
    /// checkpoint and returns [`HdbscanError::Interrupted`]: this estimator has no
    /// usable partial result. With an observer that always continues, the
    /// result is bit-identical to `fit`.
    ///
    /// [`Progress`]: crate::Progress
    pub fn fit_with<F>(
        &self,
        data: ArrayView2<'_, f64>,
        observer: F,
    ) -> Result<HdbscanModel, HdbscanError>
    where
        F: FnMut(&Progress) -> ControlFlow<()>,
    {
        self.fit_observed(data, &mut Checkpoints::new(Watch(observer)))
    }

    pub(crate) fn fit_observed<O: Observe>(
        &self,
        data: ArrayView2<'_, f64>,
        checkpoints: &mut Checkpoints<O>,
    ) -> Result<HdbscanModel, HdbscanError> {
        let n = data.nrows();
        if n == 0 {
            return Err(HdbscanError::EmptyInput);
        }
        if self.min_cluster_size < 2 {
            return Err(HdbscanError::InvalidMinClusterSize(self.min_cluster_size));
        }
        let ms = self.effective_min_samples();
        if ms < 1 {
            return Err(HdbscanError::InvalidMinSamples(ms));
        }
        if let Some(explicit) = self.min_samples.filter(|&m| m >= n) {
            return Err(HdbscanError::MinSamplesTooLarge {
                min_samples: explicit,
                n_samples: n,
            });
        }
        if !self.cluster_selection_epsilon.is_finite() || self.cluster_selection_epsilon < 0.0 {
            return Err(HdbscanError::InvalidEpsilon(self.cluster_selection_epsilon));
        }
        if !data.iter().all(|v| v.is_finite()) {
            return Err(HdbscanError::NonFiniteInput);
        }

        // Fewer points than min_cluster_size cannot form any valid cluster.
        if n < self.min_cluster_size {
            return Ok(HdbscanModel {
                labels: Array1::from_elem(n, -1),
                probabilities: Array1::zeros(n),
                cluster_persistence: Array1::zeros(0),
            });
        }

        // Stage 1: pairwise distances + core distances
        let stopped = |_| HdbscanError::Interrupted;
        let dist_matrix = pairwise_distances(data, self.metric, checkpoints).map_err(stopped)?;
        checkpoints
            .enter(Phase::Tree, Total::Unknown)
            .map_err(stopped)?;
        let core_dist = core_distances(&dist_matrix, ms);

        // Stage 2: MST over mutual reachability graph
        let mst = minimum_spanning_tree(&dist_matrix, &core_dist);

        // Stage 3: condensed tree
        let condensed = build_condensed_tree(&mst, n, self.min_cluster_size);

        // Stage 4: extract clusters
        let (labels, persistence, cluster_deaths) = extract_clusters(
            &condensed,
            n,
            self.cluster_selection_method,
            self.cluster_selection_epsilon,
            self.allow_single_cluster,
        );

        // Stage 5: membership probabilities
        let probabilities = membership_probabilities(&condensed, &labels, n, &cluster_deaths);

        Ok(HdbscanModel {
            labels: Array1::from_vec(labels),
            probabilities: Array1::from_vec(probabilities),
            cluster_persistence: Array1::from_vec(persistence),
        })
    }

    /// Cluster `data` and return the label of each sample (-1 for noise):
    /// [`fit`](Self::fit) followed by [`HdbscanModel::into_labels`].
    pub fn fit_predict(&self, data: ArrayView2<'_, f64>) -> Result<Array1<i32>, HdbscanError> {
        Ok(self.fit(data)?.into_labels())
    }

    /// [`fit_predict`](Self::fit_predict) with an observer, as
    /// [`fit_with`](Self::fit_with).
    pub fn fit_predict_with<F>(
        &self,
        data: ArrayView2<'_, f64>,
        observer: F,
    ) -> Result<Array1<i32>, HdbscanError>
    where
        F: FnMut(&Progress) -> ControlFlow<()>,
    {
        Ok(self.fit_with(data, observer)?.into_labels())
    }
}
