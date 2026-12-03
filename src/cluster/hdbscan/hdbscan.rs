use ndarray::ArrayView2;

use super::condensed_tree::build_condensed_tree;
use super::core_distance::{core_distances, pairwise_distances};
use super::distance::DistanceMetric;
use super::error::HdbscanError;
use super::extraction::{ClusterSelectionMethod, extract_clusters};
use super::membership::membership_probabilities;
use super::mst::minimum_spanning_tree;

/// Result of HDBSCAN clustering.
#[derive(Debug, Clone)]
pub struct HdbscanResult {
    /// Cluster label per sample. -1 = noise.
    pub labels: Vec<i32>,
    /// Membership strength per sample. 0.0 for noise.
    pub probabilities: Vec<f64>,
    /// Stability score per cluster (indexed by cluster label).
    pub cluster_persistence: Vec<f64>,
}

/// HDBSCAN clusterer. Builder pattern — set parameters, then call `fit`.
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

    pub fn min_cluster_size(mut self, n: usize) -> Self {
        self.min_cluster_size = n;
        self
    }

    pub fn min_samples(mut self, n: usize) -> Self {
        self.min_samples = Some(n);
        self
    }

    pub fn metric(mut self, m: DistanceMetric) -> Self {
        self.metric = m;
        self
    }

    pub fn cluster_selection_epsilon(mut self, eps: f64) -> Self {
        self.cluster_selection_epsilon = eps;
        self
    }

    pub fn cluster_selection_method(mut self, m: ClusterSelectionMethod) -> Self {
        self.cluster_selection_method = m;
        self
    }

    pub fn allow_single_cluster(mut self, b: bool) -> Self {
        self.allow_single_cluster = b;
        self
    }

    /// The effective min_samples: explicit value, or falls back to min_cluster_size.
    fn effective_min_samples(&self) -> usize {
        self.min_samples.unwrap_or(self.min_cluster_size)
    }

    pub fn fit(&self, data: ArrayView2<'_, f64>) -> Result<HdbscanResult, HdbscanError> {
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
        if !self.cluster_selection_epsilon.is_finite() || self.cluster_selection_epsilon < 0.0 {
            return Err(HdbscanError::InvalidEpsilon(self.cluster_selection_epsilon));
        }
        if !data.iter().all(|v| v.is_finite()) {
            return Err(HdbscanError::DegenerateDistances);
        }

        // Fewer points than min_cluster_size cannot form any valid cluster.
        if n < self.min_cluster_size {
            return Ok(HdbscanResult {
                labels: vec![-1; n],
                probabilities: vec![0.0; n],
                cluster_persistence: vec![],
            });
        }

        // Stage 1: pairwise distances + core distances
        let dist_matrix = pairwise_distances(data, self.metric);
        let core_dist = core_distances(data, ms, self.metric);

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

        Ok(HdbscanResult {
            labels,
            probabilities,
            cluster_persistence: persistence,
        })
    }
}
