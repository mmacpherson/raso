//! Exact agglomerative clustering with a complete dendrogram.
use super::{ClusterError, DistanceMetric, common::validate_data};
use ndarray::{Array1, Array2, ArrayView2};
use std::{cmp::Ordering, collections::BinaryHeap};

/// Cluster linkage criterion. Ward requires Euclidean distances.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Linkage {
    #[default]
    Ward,
    Complete,
    Average,
    Single,
}

/// Hierarchical clustering. Tied minimum distances are resolved by ascending
/// node IDs. Leaves are 0..n; merge i creates node n+i. Ward heights equal
/// sqrt(2 * increase in within-cluster sum of squares), as in scipy/sklearn.
#[derive(Debug, Clone)]
pub struct Agglomerative {
    n_clusters: usize,
    linkage: Linkage,
    metric: DistanceMetric,
    labels: Option<Array1<i32>>,
    children: Option<Array2<usize>>,
    distances: Option<Array1<f64>>,
}
impl Default for Agglomerative {
    fn default() -> Self {
        Self {
            n_clusters: 2,
            linkage: Linkage::Ward,
            metric: DistanceMetric::Euclidean,
            labels: None,
            children: None,
            distances: None,
        }
    }
}
impl Agglomerative {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn n_clusters(mut self, n_clusters: usize) -> Self {
        self.n_clusters = n_clusters;
        self
    }
    pub fn linkage(mut self, linkage: Linkage) -> Self {
        self.linkage = linkage;
        self
    }
    pub fn metric(mut self, metric: DistanceMetric) -> Self {
        self.metric = metric;
        self
    }
    pub fn labels(&self) -> Option<&Array1<i32>> {
        self.labels.as_ref()
    }
    pub fn children(&self) -> Option<&Array2<usize>> {
        self.children.as_ref()
    }
    pub fn distances(&self) -> Option<&Array1<f64>> {
        self.distances.as_ref()
    }

    /// Build all n-1 merges, then cut at the requested cluster count.
    /// Uses O(n²) storage and O(n² log n) heap operations.
    pub fn fit(&mut self, data: ArrayView2<'_, f64>) -> Result<&mut Self, ClusterError> {
        validate_data(data)?;
        let n = data.nrows();
        if self.n_clusters == 0 || self.n_clusters > n {
            return Err(ClusterError::InvalidParameter(
                "n_clusters must be between one and n_samples",
            ));
        }
        if n > i32::MAX as usize {
            return Err(ClusterError::InvalidInput(
                "too many samples for i32 labels",
            ));
        }
        if self.linkage == Linkage::Ward && self.metric != DistanceMetric::Euclidean {
            return Err(ClusterError::InvalidParameter(
                "Ward linkage requires Euclidean distance",
            ));
        }
        let total = 2 * n - 1;
        // Store the lower triangle, including diagonal slots, to halve memory.
        let mut pair_distances: Vec<Vec<f64>> = (0..total).map(|i| vec![0.; i + 1]).collect();
        for (i, row) in pair_distances.iter_mut().take(n).enumerate() {
            for (j, slot) in row.iter_mut().take(i).enumerate() {
                *slot = self.metric.distance(data.row(i), data.row(j))?;
            }
        }
        let mut candidates = BinaryHeap::new();
        for (b, row) in pair_distances.iter().take(n).enumerate() {
            for (a, &distance) in row.iter().take(b).enumerate() {
                candidates.push(Candidate { distance, a, b });
            }
        }
        let mut active = vec![false; total];
        active[..n].fill(true);
        let mut sizes = vec![1usize; total];
        let mut children = Array2::zeros((n - 1, 2));
        let mut heights = Array1::zeros(n - 1);
        for step in 0..n - 1 {
            let node = n + step;
            let Candidate {
                distance: height,
                a,
                b,
            } = loop {
                let candidate = candidates
                    .pop()
                    .ok_or(ClusterError::NumericalError("missing linkage candidate"))?;
                if active[candidate.a] && active[candidate.b] {
                    break candidate;
                }
            };
            if !height.is_finite() {
                return Err(ClusterError::NumericalError("non-finite linkage distance"));
            }
            children[[step, 0]] = a;
            children[[step, 1]] = b;
            heights[step] = height;
            active[a] = false;
            active[b] = false;
            sizes[node] = sizes[a] + sizes[b];
            for c in 0..node {
                if !active[c] {
                    continue;
                }
                let ac = pair_distances[a.max(c)][a.min(c)];
                let bc = pair_distances[b.max(c)][b.min(c)];
                let next = match self.linkage {
                    Linkage::Single => ac.min(bc),
                    Linkage::Complete => ac.max(bc),
                    Linkage::Average => {
                        let weight = sizes[a] as f64 / sizes[node] as f64;
                        // A convex combination avoids sum-of-distances overflow.
                        if ac >= bc {
                            bc + (ac - bc) * weight
                        } else {
                            ac + (bc - ac) * (1. - weight)
                        }
                    }
                    Linkage::Ward => {
                        // Normalize before squaring so both very small and very
                        // large representable distances retain meaningful heights.
                        let scale = ac.max(bc).max(height);
                        if scale == 0. {
                            0.
                        } else {
                            let denom = (sizes[node] + sizes[c]) as f64;
                            let wa = (sizes[a] + sizes[c]) as f64 / denom;
                            let wb = (sizes[b] + sizes[c]) as f64 / denom;
                            let wc = sizes[c] as f64 / denom;
                            let square = wa * (ac / scale).powi(2) + wb * (bc / scale).powi(2)
                                - wc * (height / scale).powi(2);
                            scale * square.max(0.).sqrt()
                        }
                    }
                };
                if !next.is_finite() {
                    return Err(ClusterError::NumericalError(
                        "linkage distance exceeds f64 range",
                    ));
                }
                pair_distances[node][c] = next;
                candidates.push(Candidate {
                    distance: next,
                    a: c,
                    b: node,
                });
            }
            active[node] = true;
        }
        // Each node retains a leaf representative; union only the prefix of
        // the full dendrogram needed for the cut.
        let mut representatives: Vec<usize> = (0..total).collect();
        let mut parents: Vec<usize> = (0..n).collect();
        for step in 0..n - self.n_clusters {
            let a = root(&mut parents, representatives[children[[step, 0]]]);
            let b = root(&mut parents, representatives[children[[step, 1]]]);
            parents[b] = a;
            representatives[n + step] = a;
        }
        let mut labels = Array1::zeros(n);
        let mut root_labels = vec![None; n];
        let mut next_label = 0;
        for i in 0..n {
            let representative = root(&mut parents, i);
            labels[i] = *root_labels[representative].get_or_insert_with(|| {
                let label = next_label;
                next_label += 1;
                label
            });
        }
        self.labels = Some(labels);
        self.children = Some(children);
        self.distances = Some(heights);
        Ok(self)
    }
    pub fn fit_predict(&mut self, data: ArrayView2<'_, f64>) -> Result<Array1<i32>, ClusterError> {
        self.fit(data)?;
        Ok(self.labels.as_ref().expect("fit populated labels").clone())
    }
}
fn root(parents: &mut [usize], mut node: usize) -> usize {
    while parents[node] != node {
        parents[node] = parents[parents[node]];
        node = parents[node];
    }
    node
}

// Reverse comparison turns BinaryHeap into a minimum queue; node IDs provide
// deterministic lexicographic tie breaking. Only finite distances are inserted.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Candidate {
    distance: f64,
    a: usize,
    b: usize,
}
impl Eq for Candidate {}
impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .distance
            .total_cmp(&self.distance)
            .then_with(|| other.a.cmp(&self.a))
            .then_with(|| other.b.cmp(&self.b))
    }
}
