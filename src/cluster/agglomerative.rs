//! Exact agglomerative clustering with a complete dendrogram.
use super::{ClusterError, DistanceMetric, common::validate_data};
use crate::Progress;
use crate::progress::{Checkpoints, Observe, Phase, ROW_BLOCK, Silent, Total, Watch, row_blocks};
use ndarray::{Array1, Array2, ArrayView2};
use std::cmp::Ordering;
use std::ops::ControlFlow;

/// Cluster linkage criterion. Ward requires Euclidean distances.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Linkage {
    /// Merge the pair that least increases the within-cluster sum of
    /// squares. The default.
    #[default]
    Ward,
    /// Cluster distance is the largest pairwise distance between members.
    Complete,
    /// Cluster distance is the mean pairwise distance between members.
    Average,
    /// Cluster distance is the smallest pairwise distance between members.
    Single,
}

/// Hierarchical clustering. Leaves are 0..n; merge i creates node n+i, and
/// each row of `children` lists the lower node ID first. Ward heights equal
/// sqrt(2 * increase in within-cluster sum of squares), as in scipy/sklearn.
///
/// Given the same pairwise distances, the tree, heights, merge order and cuts
/// equal SciPy 1.18.1's `linkage` (and so scikit-learn's), ties included:
/// single linkage follows SciPy's `mst_single_linkage` and the others its
/// `nn_chain`, with the same scan order, strict-less-than comparisons and
/// update arithmetic (an overflow-safe form takes over only where SciPy's
/// would overflow or underflow). Merges are then stably sorted by height and
/// renumbered in that order, as SciPy's `label` does, and the k-cluster cut
/// undoes the last k-1 merges, as `cut_tree` and scikit-learn do.
#[derive(Debug, Clone)]
pub struct Agglomerative {
    n_clusters: usize,
    linkage: Linkage,
    metric: DistanceMetric,
}

/// A fitted agglomerative clustering, returned by [`Agglomerative::fit`]:
/// the cut labels and the full merge tree. Agglomerative clustering defines
/// no prediction for new samples.
#[derive(Debug, Clone)]
pub struct AgglomerativeModel {
    labels: Array1<i32>,
    children: Array2<usize>,
    distances: Array1<f64>,
}

impl AgglomerativeModel {
    /// Cluster index of each training sample, in `0..n_clusters`, numbered in
    /// order of first appearance.
    pub fn labels(&self) -> &Array1<i32> {
        &self.labels
    }
    /// The merges, shape `(n_samples - 1, 2)`: row `i` holds the two nodes
    /// joined to create node `n_samples + i`, lower ID first.
    pub fn children(&self) -> &Array2<usize> {
        &self.children
    }
    /// Height of each merge in [`children`](Self::children), in
    /// non-decreasing order.
    pub fn distances(&self) -> &Array1<f64> {
        &self.distances
    }
    /// The cluster labels, consuming the model.
    pub fn into_labels(self) -> Array1<i32> {
        self.labels
    }
}
impl Default for Agglomerative {
    fn default() -> Self {
        Self {
            n_clusters: 2,
            linkage: Linkage::Ward,
            metric: DistanceMetric::Euclidean,
        }
    }
}
impl Agglomerative {
    /// Create an agglomerative clusterer with the default parameters.
    pub fn new() -> Self {
        Self::default()
    }
    /// Number of clusters to cut the tree into (default 2). Must be between
    /// 1 and the number of samples.
    #[must_use]
    pub fn n_clusters(mut self, n_clusters: usize) -> Self {
        self.n_clusters = n_clusters;
        self
    }
    /// Linkage criterion (default [`Linkage::Ward`]).
    #[must_use]
    pub fn linkage(mut self, linkage: Linkage) -> Self {
        self.linkage = linkage;
        self
    }
    /// Distance metric (default Euclidean). Under cosine distance a zero
    /// vector is at distance 1 from any nonzero vector and 0 from another
    /// zero vector; see [`DistanceMetric`].
    #[must_use]
    pub fn metric(mut self, metric: DistanceMetric) -> Self {
        self.metric = metric;
        self
    }
    /// Build all n-1 merges, then cut at the requested cluster count.
    ///
    /// Single linkage runs Prim's minimum spanning tree algorithm with O(n)
    /// working memory, evaluating each pairwise distance once. Complete,
    /// average and Ward linkage run the nearest-neighbour chain algorithm over
    /// a condensed n(n-1)/2 distance matrix. Both take O(n²) distance
    /// evaluations and O(n²) further work.
    pub fn fit(&self, data: ArrayView2<'_, f64>) -> Result<AgglomerativeModel, ClusterError> {
        self.fit_observed(data, &mut Checkpoints::new(Silent))
    }

    /// [`fit`](Self::fit), calling `observer` with [`Progress`] at
    /// each checkpoint: for single linkage, a `Tree` segment whose units are the `n - 1` merges; for the others, a `Neighbors` segment for the distances in blocks of rows, then the merges.
    ///
    /// If the observer returns `ControlFlow::Break(())`, the fit stops at that
    /// checkpoint and returns [`ClusterError::Interrupted`]: this estimator has no
    /// usable partial result. With an observer that always continues, the
    /// result is bit-identical to `fit`.
    ///
    /// [`Progress`]: crate::Progress
    pub fn fit_with<F>(
        &self,
        data: ArrayView2<'_, f64>,
        observer: F,
    ) -> Result<AgglomerativeModel, ClusterError>
    where
        F: FnMut(&Progress) -> ControlFlow<()>,
    {
        self.fit_observed(data, &mut Checkpoints::new(Watch(observer)))
    }

    pub(crate) fn fit_observed<O: Observe>(
        &self,
        data: ArrayView2<'_, f64>,
        checkpoints: &mut Checkpoints<O>,
    ) -> Result<AgglomerativeModel, ClusterError> {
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
        let mut merges = match self.linkage {
            Linkage::Single => self.minimum_spanning_tree(data, checkpoints)?,
            _ => self.nearest_neighbour_chain(data, checkpoints)?,
        };
        // Stable, like SciPy's `argsort(kind='mergesort')`: equal heights keep
        // the order in which the algorithm found them. All heights are finite.
        merges.sort_by(|a, b| a.height.partial_cmp(&b.height).unwrap_or(Ordering::Equal));
        let (children, heights) = relabel(&merges, n);
        // Each node retains a leaf representative; union only the prefix of
        // the full dendrogram needed for the cut.
        let total = 2 * n - 1;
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
        Ok(AgglomerativeModel {
            labels,
            children,
            distances: heights,
        })
    }

    /// Prim's algorithm from point 0, as SciPy's `mst_single_linkage`: after
    /// adding x, lower each outside point's distance to the tree with x, then
    /// add the outside point of least distance, lowest index on ties. Each
    /// edge is recorded as the merge (previous point, new point).
    fn minimum_spanning_tree<O: Observe>(
        &self,
        data: ArrayView2<'_, f64>,
        checkpoints: &mut Checkpoints<O>,
    ) -> Result<Vec<Merge>, ClusterError> {
        let n = data.nrows();
        let stopped = |_| ClusterError::Interrupted;
        checkpoints
            .enter(Phase::Tree, Total::Exact(n.saturating_sub(1)))
            .map_err(stopped)?;
        let mut in_tree = vec![false; n];
        let mut to_tree = vec![f64::INFINITY; n];
        let mut merges = Vec::with_capacity(n - 1);
        let mut x = 0;
        for _ in 1..n {
            in_tree[x] = true;
            let mut nearest = None;
            let mut current = f64::INFINITY;
            for i in 0..n {
                if in_tree[i] {
                    continue;
                }
                let distance = self
                    .metric
                    .distance(data.row(x.min(i)), data.row(x.max(i)))?;
                if to_tree[i] > distance {
                    to_tree[i] = distance;
                }
                if to_tree[i] < current {
                    nearest = Some(i);
                    current = to_tree[i];
                }
            }
            let y = nearest.ok_or(ClusterError::NumericalError("missing linkage candidate"))?;
            merges.push(Merge {
                a: x,
                b: y,
                height: current,
            });
            x = y;
            checkpoints.step().map_err(stopped)?;
        }
        Ok(merges)
    }

    /// The nearest-neighbour chain, as SciPy's `nn_chain`. Clusters live in
    /// slots 0..n. An empty chain starts from the lowest live slot. Each step
    /// scans live slots in ascending order for a strictly smaller distance,
    /// starting from the distance to the previous chain element, so the
    /// previous element wins ties and other ties go to the lowest slot. When
    /// the previous element is nearest, the last two elements are popped and
    /// merged: the union takes the higher slot and the lower one empties.
    fn nearest_neighbour_chain<O: Observe>(
        &self,
        data: ArrayView2<'_, f64>,
        checkpoints: &mut Checkpoints<O>,
    ) -> Result<Vec<Merge>, ClusterError> {
        let n = data.nrows();
        let stopped = |_| ClusterError::Interrupted;
        let mut d = Condensed::new(n)?;
        checkpoints
            .enter(Phase::Neighbors, Total::Exact(row_blocks(n)))
            .map_err(stopped)?;
        for i in 0..n {
            for j in i + 1..n {
                d.set(i, j, self.metric.distance(data.row(i), data.row(j))?);
            }
            if (i + 1) % ROW_BLOCK == 0 || i + 1 == n {
                checkpoints.step().map_err(stopped)?;
            }
        }
        checkpoints
            .enter(Phase::Tree, Total::Exact(n.saturating_sub(1)))
            .map_err(stopped)?;
        // Zero marks a slot whose cluster was merged away.
        let mut sizes = vec![1usize; n];
        let mut chain: Vec<usize> = Vec::with_capacity(n);
        let mut merges = Vec::with_capacity(n.saturating_sub(1));
        for _ in 1..n {
            if chain.is_empty() {
                let first = sizes.iter().position(|&size| size > 0);
                chain.push(first.ok_or(ClusterError::NumericalError("missing linkage candidate"))?);
            }
            let (x, y, height) = loop {
                let x = chain[chain.len() - 1];
                let previous = chain.len().checked_sub(2).map(|k| chain[k]);
                let (mut y, mut current) = match previous {
                    Some(p) => (p, d.get(x, p)),
                    None => (x, f64::INFINITY),
                };
                for (i, &size) in sizes.iter().enumerate() {
                    if size == 0 || i == x {
                        continue;
                    }
                    let distance = d.get(x, i);
                    if distance < current {
                        current = distance;
                        y = i;
                    }
                }
                if y == x {
                    return Err(ClusterError::NumericalError("missing linkage candidate"));
                }
                if Some(y) == previous {
                    break (x, y, current);
                }
                chain.push(y);
            };
            chain.truncate(chain.len() - 2);
            let (x, y) = (x.min(y), x.max(y));
            let (nx, ny) = (sizes[x], sizes[y]);
            merges.push(Merge { a: x, b: y, height });
            sizes[x] = 0;
            sizes[y] = nx + ny;
            for (i, &ni) in sizes.iter().enumerate() {
                if ni == 0 || i == y {
                    continue;
                }
                let next = self.update(d.get(i, x), d.get(i, y), height, nx, ny, ni);
                if !next.is_finite() {
                    return Err(ClusterError::NumericalOverflow);
                }
                d.set(i, y, next);
            }
            checkpoints.step().map_err(stopped)?;
        }
        Ok(merges)
    }

    /// Lance–Williams distance from cluster i to the union of x and y. Where
    /// intermediates stay in range this is SciPy's arithmetic, operation for
    /// operation, so ties resolve the same way; otherwise an overflow-safe
    /// form of the same quantity.
    #[inline]
    fn update(&self, xi: f64, yi: f64, xy: f64, nx: usize, ny: usize, ni: usize) -> f64 {
        match self.linkage {
            Linkage::Single => xi.min(yi),
            Linkage::Complete => xi.max(yi),
            Linkage::Average => {
                let (fx, fy) = (nx as f64, ny as f64);
                let direct = (fx * xi + fy * yi) / (fx + fy);
                if direct.is_finite() {
                    return direct;
                }
                // A convex combination avoids sum-of-distances overflow.
                let weight = fx / (fx + fy);
                if xi >= yi {
                    yi + (xi - yi) * weight
                } else {
                    xi + (yi - xi) * (1. - weight)
                }
            }
            Linkage::Ward => {
                let scale = xi.max(yi).max(xy);
                if scale == 0. {
                    return 0.;
                }
                if (WARD_DIRECT_MIN..=WARD_DIRECT_MAX).contains(&scale) {
                    // Squares of the largest operand stay normal and finite;
                    // squares of much smaller ones are below its rounding.
                    let t = 1.0 / (nx + ny + ni) as f64;
                    let square = (ni + nx) as f64 * t * xi * xi + (ni + ny) as f64 * t * yi * yi
                        - ni as f64 * t * xy * xy;
                    return square.max(0.).sqrt();
                }
                // Normalize before squaring so both very small and very
                // large representable distances retain meaningful heights.
                let denom = (nx + ny + ni) as f64;
                let wx = (nx + ni) as f64 / denom;
                let wy = (ny + ni) as f64 / denom;
                let wi = ni as f64 / denom;
                let square = wx * (xi / scale).powi(2) + wy * (yi / scale).powi(2)
                    - wi * (xy / scale).powi(2);
                scale * square.max(0.).sqrt()
            }
        }
    }
    /// Fit to `data` and return the cluster index of each sample:
    /// [`fit`](Self::fit) followed by [`AgglomerativeModel::into_labels`].
    pub fn fit_predict(&self, data: ArrayView2<'_, f64>) -> Result<Array1<i32>, ClusterError> {
        Ok(self.fit(data)?.into_labels())
    }

    /// [`fit_predict`](Self::fit_predict) with an observer, as
    /// [`fit_with`](Self::fit_with).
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
}
fn root(parents: &mut [usize], mut node: usize) -> usize {
    while parents[node] != node {
        parents[node] = parents[parents[node]];
        node = parents[node];
    }
    node
}

/// Outside this range of the largest operand, Ward switches to the scaled
/// update: 2^±450, so squares lie within 2^±900.
const WARD_DIRECT_MIN: f64 = 3.4826969137689513e-136;
const WARD_DIRECT_MAX: f64 = 2.871368678340045e135;

/// A merge as the algorithm finds it: a and b are leaf indices standing for
/// the clusters that hold them (SciPy's Z[:, :2] before `label`). `relabel`
/// turns them into node IDs.
#[derive(Debug, Clone, Copy)]
struct Merge {
    a: usize,
    b: usize,
    height: f64,
}

/// SciPy's `label`: replay merges in sorted order through a union-find over
/// node IDs, naming each merge's operands by the current roots of its two
/// slots (lower ID first) and the new node n + step.
fn relabel(merges: &[Merge], n: usize) -> (Array2<usize>, Array1<f64>) {
    let mut parents: Vec<usize> = (0..2 * n - 1).collect();
    let mut children = Array2::zeros((n - 1, 2));
    let mut heights = Array1::zeros(n - 1);
    for (step, merge) in merges.iter().enumerate() {
        let a = root(&mut parents, merge.a);
        let b = root(&mut parents, merge.b);
        let node = n + step;
        parents[a] = node;
        parents[b] = node;
        children[[step, 0]] = a.min(b);
        children[[step, 1]] = a.max(b);
        heights[step] = merge.height;
    }
    (children, heights)
}

/// Strict upper triangle of a symmetric n x n matrix, row-major, as SciPy's
/// condensed distance matrix.
struct Condensed {
    /// `offsets[i] + j` indexes (i, j) for i < j.
    offsets: Vec<usize>,
    values: Vec<f64>,
}
impl Condensed {
    fn new(n: usize) -> Result<Self, ClusterError> {
        let too_many =
            ClusterError::InvalidInput("too many samples for a pairwise distance matrix");
        let len = n
            .checked_mul(n.saturating_sub(1))
            .map(|v| v / 2)
            .ok_or(too_many.clone())?;
        let mut values = Vec::new();
        values.try_reserve_exact(len).map_err(|_| too_many)?;
        values.resize(len, 0.);
        // Row i starts at n*i - i(i+1)/2; subtract i + 1 so adding j lands on
        // column j. The subtraction can wrap, but the sum never does for
        // j > i.
        let offsets = (0..n)
            .map(|i| (n * i - i * (i + 1) / 2).wrapping_sub(i + 1))
            .collect();
        Ok(Self { offsets, values })
    }
    #[inline]
    fn index(&self, i: usize, j: usize) -> usize {
        let (i, j) = if i < j { (i, j) } else { (j, i) };
        self.offsets[i].wrapping_add(j)
    }
    #[inline]
    fn get(&self, i: usize, j: usize) -> f64 {
        self.values[self.index(i, j)]
    }
    #[inline]
    fn set(&mut self, i: usize, j: usize, value: f64) {
        let k = self.index(i, j);
        self.values[k] = value;
    }
}
