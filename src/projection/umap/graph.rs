use std::collections::HashMap;

use super::nn::NnIndex;

/// Sparse weighted graph representing the fuzzy simplicial set.
#[derive(Debug)]
pub struct FuzzyGraph {
    /// Number of vertices, one per input sample.
    pub n_vertices: usize,
    /// (row, col, weight) triples — symmetric after set union.
    pub edges: Vec<(usize, usize, f64)>,
}

/// Smallest bandwidth, as a fraction of the mean neighbour distance
/// (umap-learn's `MIN_K_DIST_SCALE`).
const MIN_K_DIST_SCALE: f64 = 1e-3;

/// Construct the fuzzy simplicial set from a kNN graph.
///
/// McInnes et al. 2018, Algorithm 1, with umap-learn's `smooth_knn_dist`
/// rules: `rho` is the distance to the nearest neighbour at a *positive*
/// distance (0 if every neighbour is a duplicate), and the bandwidth is at
/// least `MIN_K_DIST_SCALE` (1e-3) times the row's mean neighbour distance (the
/// mean over all rows when `rho` is 0), so the graph does not depend on the
/// data's units. As in umap-learn, whose neighbour rows include the point
/// itself, each mean counts the point's own zero distance: a row's k distances
/// are summed and divided by k + 1. The distances must be finite; the fit checks them first.
pub fn fuzzy_simplicial_set(nn: &NnIndex, n_neighbors: usize) -> FuzzyGraph {
    let n = nn.indices.nrows();
    let target = (n_neighbors as f64).ln() / std::f64::consts::LN_2;
    // umap-learn's neighbour rows start with the point itself at distance 0,
    // so its means count one zero per row: k + 1 values in a row's mean.
    let mean_all = mean(nn.distances.iter(), nn.distances.len() + n);

    let mut directed: HashMap<(usize, usize), f64> = HashMap::new();

    for i in 0..n {
        let row: Vec<f64> = nn.distances.row(i).to_vec();
        let rho = row.iter().copied().find(|&d| d > 0.0).unwrap_or(0.0);
        let scale = if rho > 0.0 {
            mean(row.iter(), row.len() + 1)
        } else {
            mean_all
        };
        let sigma = bandwidth(&row, rho, target).max(MIN_K_DIST_SCALE * scale);

        for j in 0..nn.indices.ncols() {
            let neighbor = nn.indices[[i, j]];
            let d = nn.distances[[i, j]];
            let weight = if d <= rho || sigma == 0.0 {
                1.0
            } else {
                (-(d - rho) / sigma).exp()
            };
            if weight > 1e-10 {
                directed.insert((i, neighbor), weight);
            }
        }
    }

    // Symmetrize: w_sym(a,b) = w(a,b) + w(b,a) - w(a,b)*w(b,a)
    let mut symmetric: HashMap<(usize, usize), f64> = HashMap::new();
    for (&(a, b), &w_ab) in &directed {
        let key = if a <= b { (a, b) } else { (b, a) };
        let w_ba = directed.get(&(b, a)).copied().unwrap_or(0.0);
        let w_sym = w_ab + w_ba - w_ab * w_ba;
        let entry = symmetric.entry(key).or_insert(0.0);
        *entry = entry.max(w_sym);
    }

    let mut edges: Vec<(usize, usize, f64)> = symmetric
        .into_iter()
        .flat_map(|((a, b), w)| {
            if a == b {
                vec![(a, b, w)]
            } else {
                vec![(a, b, w), (b, a, w)]
            }
        })
        .collect();
    edges.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));

    FuzzyGraph {
        n_vertices: n,
        edges,
    }
}

/// The sum of `values` divided by `count` (0 when `count` is 0): their mean
/// when `count` is their number, or the mean with zeros added up to `count`.
/// Finite values whose sum overflows are divided before summing, so the result
/// is finite; otherwise the plain sum is divided, as umap-learn's `np.mean`.
fn mean<'a>(values: impl Iterator<Item = &'a f64> + Clone, count: usize) -> f64 {
    if count == 0 {
        return 0.0;
    }
    let sum = values.clone().sum::<f64>();
    if sum.is_finite() {
        sum / count as f64
    } else {
        values.map(|v| v / count as f64).sum()
    }
}

/// The bandwidth search with an absolute floor of 1e-10, as `transform`
/// uses it (see `docs/methods.md` on how `transform` differs from umap-learn).
pub(crate) fn find_sigma_from_dists(dists: &[f64], rho: f64, target: f64) -> f64 {
    bandwidth(dists, rho, target).max(1e-10)
}

/// The bandwidth whose membership sum is within 1e-5 of `target`, by
/// bisection from 1 (at most 64 steps).
fn bandwidth(dists: &[f64], rho: f64, target: f64) -> f64 {
    let mut lo = 0.0_f64;
    let mut hi = f64::INFINITY;
    let mut mid = 1.0_f64;

    for _ in 0..64 {
        let val: f64 = dists
            .iter()
            .map(|&d| {
                if d <= rho {
                    1.0
                } else {
                    (-(d - rho) / mid).exp()
                }
            })
            .sum();

        if (val - target).abs() < 1e-5 {
            break;
        }
        if val > target {
            hi = mid;
            mid = (lo + hi) / 2.0;
        } else {
            lo = mid;
            if hi.is_infinite() {
                mid *= 2.0;
            } else {
                mid = (lo + hi) / 2.0;
            }
        }
    }
    mid
}

/// Agreement with umap-learn 0.6.0's `fuzzy_simplicial_set` on small fixed
/// datasets; fixture from tests/fixtures/generate/umap_graph.py.
///
/// raso's `n_neighbors` counts other points; umap-learn counts the point as its
/// own first neighbour. So raso at `k` uses as many other points as umap-learn
/// at `k + 1`: a conversion of the count, not an identity of graphs. On the four
/// measured datasets (no exact ties or duplicates) the edges are the same and
/// the weights differ, because raso's bandwidth search aims for log2(k) and
/// umap-learn's for log2(k + 1); with umap-learn's target substituted they
/// agree within float32 arithmetic and the 1e-5 tolerance of both bandwidth
/// searches. Exact duplicate points agree too, since raso 0.4.1 (rho is the
/// nearest positive distance and the bandwidth floor is relative, as in
/// umap-learn). One six-point case pins a known exception: near-duplicate
/// clusters, where raso's target leaves memberships at or below 1e-10 that
/// raso drops. At equal values the edges differ, which documents the
/// convention.
#[cfg(test)]
mod reference {
    use std::collections::{BTreeMap, HashMap};

    use ndarray::Array2;
    use serde_json::Value;

    use super::{MIN_K_DIST_SCALE, bandwidth, fuzzy_simplicial_set};
    use crate::projection::umap::distance::DistanceMetric;
    use crate::projection::umap::nn::knn_search;

    const FIXTURE: &str = include_str!("../../../tests/fixtures/umap/fuzzy_graph.json");

    /// umap-learn computes memberships in float32, and both libraries stop the
    /// bandwidth search once the membership sum is within 1e-5 of its target.
    /// With the same target the largest difference over the matching cases is
    /// 6.124e-6 (`swiss_roll_240_k4`).
    const SAME_TARGET_TOLERANCE: f64 = 1e-5;

    /// Bound on the largest difference between raso's own weights and
    /// umap-learn's at `k + 1`, whose bandwidth target differs. It grows as `k`
    /// falls; measured: 0.0225 (`swiss_roll_240`, raso 14), 0.0243 (`blobs`,
    /// 14), 0.0589 (`s_curve`, 9), 0.276 (`swiss_roll_240_k4`, 4) and 0.828
    /// (`swiss_roll_240_k2`, 2, where raso's target log2(2) = 1 leaves the
    /// second neighbour's membership to the bandwidth floor).
    fn raso_bound(name: &str) -> f64 {
        match name {
            "swiss_roll_240" | "blobs" => 0.03,
            "s_curve" => 0.07,
            "swiss_roll_240_k4" => 0.3,
            "swiss_roll_240_k2" => 0.85,
            "floor_active" => 0.25,
            other => panic!("no bound recorded for {other}"),
        }
    }

    type Edges = BTreeMap<(usize, usize), f64>;

    /// Every case, the documented differences included.
    fn all_cases() -> Vec<Value> {
        let all: Value = serde_json::from_str(FIXTURE).unwrap();
        assert_eq!(all["packages"]["umap-learn"], "0.6.0");
        all["cases"].as_array().unwrap().clone()
    }

    /// The cases where the count conversion gives the same edges.
    fn cases() -> Vec<Value> {
        all_cases()
            .into_iter()
            .filter(|c| c["difference"].is_null())
            .collect()
    }

    fn difference(name: &str) -> Value {
        all_cases()
            .into_iter()
            .find(|c| c["name"] == name && !c["difference"].is_null())
            .unwrap()
    }

    fn usize_at(v: &Value) -> usize {
        usize::try_from(v.as_u64().unwrap()).unwrap()
    }

    fn input(case: &Value) -> Array2<f64> {
        let rows = case["x"].as_array().unwrap();
        let d = rows[0].as_array().unwrap().len();
        Array2::from_shape_fn((rows.len(), d), |(i, j)| rows[i][j].as_f64().unwrap())
    }

    fn reference_edges(case: &Value) -> Edges {
        let (r, c, w) = (&case["rows"], &case["cols"], &case["weights"]);
        (0..r.as_array().unwrap().len())
            .map(|e| ((usize_at(&r[e]), usize_at(&c[e])), w[e].as_f64().unwrap()))
            .collect()
    }

    fn raso_edges(x: &Array2<f64>, n_neighbors: usize) -> Edges {
        let nn = knn_search(x.view(), n_neighbors, DistanceMetric::Euclidean);
        fuzzy_simplicial_set(&nn, n_neighbors)
            .edges
            .into_iter()
            .map(|(a, b, w)| ((a, b), w))
            .collect()
    }

    /// A test-only copy of the weight formula and fuzzy union of
    /// [`fuzzy_simplicial_set`], with the bandwidth target as a parameter. It
    /// exists so that umap-learn's target can be substituted without changing
    /// the library; `copy_with_rasos_target_reproduces_raso` keeps it from
    /// drifting from the library unnoticed.
    fn edges_with_target(x: &Array2<f64>, k: usize, target: f64) -> Edges {
        let nn = knn_search(x.view(), k, DistanceMetric::Euclidean);
        let mut directed = HashMap::new();
        for i in 0..x.nrows() {
            let dists = nn.distances.row(i).to_vec();
            let rho = dists.iter().copied().find(|&d| d > 0.0).unwrap_or(0.0);
            let scale = if rho > 0.0 {
                dists.iter().sum::<f64>() / (dists.len() + 1) as f64
            } else {
                nn.distances.iter().sum::<f64>() / (nn.distances.len() + x.nrows()) as f64
            };
            let sigma = bandwidth(&dists, rho, target).max(MIN_K_DIST_SCALE * scale);
            for (j, &d) in dists.iter().enumerate() {
                let w = if d <= rho || sigma == 0.0 {
                    1.0
                } else {
                    (-(d - rho) / sigma).exp()
                };
                if w > 1e-10 {
                    directed.insert((i, nn.indices[[i, j]]), w);
                }
            }
        }
        let mut edges = Edges::new();
        for (&(a, b), &w_ab) in &directed {
            let w_ba = directed.get(&(b, a)).copied().unwrap_or(0.0);
            let w = w_ab + w_ba - w_ab * w_ba;
            edges.insert((a, b), w);
            edges.insert((b, a), w);
        }
        edges
    }

    /// Edges in one graph only, and the largest weight difference on shared edges.
    fn compare(ours: &Edges, theirs: &Edges) -> (usize, f64) {
        let only = ours.keys().filter(|k| !theirs.contains_key(k)).count()
            + theirs.keys().filter(|k| !ours.contains_key(k)).count();
        let largest = ours
            .iter()
            .filter_map(|(k, w)| theirs.get(k).map(|v| (w - v).abs()))
            .fold(0.0, f64::max);
        (only, largest)
    }

    fn shifted(case: &Value) -> (&str, usize) {
        let k = usize_at(&case["raso_n_neighbors"]);
        assert_eq!(usize_at(&case["umap_n_neighbors"]), k + 1);
        (case["name"].as_str().unwrap(), k)
    }

    #[test]
    fn raso_k_has_umap_learns_k_plus_one_edges() {
        for case in cases() {
            let (name, k) = shifted(&case);
            let (only, largest) = compare(&raso_edges(&input(&case), k), &reference_edges(&case));
            assert_eq!(only, 0, "{name}: edge sets differ");
            assert!(
                largest <= raso_bound(name),
                "{name}: weight difference {largest:e}"
            );
        }
    }

    #[test]
    fn with_umap_learns_target_the_weights_agree() {
        for case in cases() {
            let (name, k) = shifted(&case);
            let target = ((k + 1) as f64).log2();
            let ours = edges_with_target(&input(&case), k, target);
            let (only, largest) = compare(&ours, &reference_edges(&case));
            assert_eq!(only, 0, "{name}: edge sets differ");
            assert!(
                largest <= SAME_TARGET_TOLERANCE,
                "{name}: weight difference {largest:e}"
            );
        }
    }

    #[test]
    fn copy_with_rasos_target_reproduces_raso() {
        for case in all_cases() {
            let (name, k) = shifted(&case);
            let x = input(&case);
            let copy = edges_with_target(&x, k, (k as f64).log2());
            assert_eq!(copy, raso_edges(&x, k), "{name}");
        }
    }

    #[test]
    fn equal_values_give_different_edges() {
        for case in cases() {
            let name = case["name"].as_str().unwrap();
            let k = usize_at(&case["umap_n_neighbors"]);
            // With k = n - 1 both counts give the complete graph.
            if k + 1 >= input(&case).nrows() {
                continue;
            }
            let (only, _) = compare(&raso_edges(&input(&case), k), &reference_edges(&case));
            assert!(only > 0, "{name}: the edge sets are equal");
        }
    }

    /// Exact duplicates at raso 3 against umap-learn 4. With umap-learn's
    /// target the weights agree: rho is the nearest positive distance and the
    /// bandwidth floor is relative in both (before 0.4.1 raso took rho = 0 for
    /// a duplicate, and the difference was 0.382). raso's own target leaves 4
    /// directed memberships at or below 1e-10, which it drops.
    #[test]
    fn duplicates_agree_with_umap_learns_target() {
        let case = difference("duplicates");
        let (_, k) = shifted(&case);
        let x = input(&case);
        let theirs = reference_edges(&case);
        assert_eq!(compare(&raso_edges(&x, k), &theirs).0, 4);
        let (only, largest) = compare(&edges_with_target(&x, k, ((k + 1) as f64).log2()), &theirs);
        assert_eq!(only, 0);
        assert!(largest <= SAME_TARGET_TOLERANCE, "{largest:e}");
    }

    /// The graph does not depend on the data's units down to 1e-14: the
    /// bandwidth floor is relative to the mean neighbour distance. Before
    /// 0.4.1 the floor was an absolute 1e-10, and below about 1e-11 nearly
    /// every membership went to 1. The search always starts at a bandwidth of
    /// 1, so at another scale it stops elsewhere within its 1e-5 tolerance on
    /// the membership sum: the weights move by up to 1.2e-5 (measured), hence
    /// 2e-5. The search's 64 steps cannot reach bandwidths near 1e+-100;
    /// that limit, shared with umap-learn, is not covered.
    #[test]
    fn graph_does_not_depend_on_scale() {
        let case = cases()
            .into_iter()
            .find(|c| c["name"] == "swiss_roll_240")
            .unwrap();
        let x = input(&case);
        for k in [14, 2] {
            let base = raso_edges(&x, k);
            for scale in [1e-6, 1e-8, 1e-10, 1e-12, 1e-14] {
                let (only, largest) = compare(&raso_edges(&(&x * scale), k), &base);
                assert_eq!(only, 0, "k {k}, scale {scale:e}");
                assert!(largest <= 2e-5, "k {k}, scale {scale:e}: {largest:e}");
            }
        }
    }

    /// Near-duplicate clusters at raso 3 against umap-learn 4: raso's target
    /// leaves memberships at or below 1e-10 that raso drops, so 10 directed
    /// edges are in umap-learn's graph only. umap-learn's target restores them.
    #[test]
    fn near_duplicates_lose_edges_to_the_target() {
        let case = difference("near_duplicates");
        let (_, k) = shifted(&case);
        let x = input(&case);
        let theirs = reference_edges(&case);
        assert_eq!(compare(&raso_edges(&x, k), &theirs).0, 10);
        let (only, largest) = compare(&edges_with_target(&x, k, ((k + 1) as f64).log2()), &theirs);
        assert_eq!(only, 0);
        assert!(largest <= SAME_TARGET_TOLERANCE, "{largest:e}");
    }
}

#[cfg(test)]
mod tests {
    use super::super::distance::DistanceMetric;
    use super::super::nn::knn_search;
    use super::{fuzzy_simplicial_set, mean};
    use ndarray::Array2;

    #[test]
    fn mean_does_not_overflow() {
        assert_eq!(mean([f64::MAX; 4].iter(), 4), f64::MAX);
        assert_eq!(mean([1.0, 2.0, 6.0].iter(), 3), 3.0);
        assert_eq!(mean([1.0, 2.0, 6.0].iter(), 4), 2.25);
    }

    /// Codex's case on PR #61: ten rows at `i * 1e307`, Manhattan, k = 9. The
    /// distances are finite but row 0's sum is not; with an infinite mean the
    /// floor is infinite and all nine neighbours get membership 1. With the
    /// mean (4.5e307 with the point's own zero) the floor is 4.5e304, which
    /// leaves only the nearest edge.
    #[test]
    fn huge_finite_distances_keep_row_zeros_nearest_edge_only() {
        let x = Array2::from_shape_fn((10, 1), |(i, _)| i as f64 * 1e307);
        let nn = knn_search(x.view(), 9, DistanceMetric::Manhattan);
        assert!(nn.distances.iter().all(|d| d.is_finite()));
        let graph = fuzzy_simplicial_set(&nn, 9);
        let from_zero: Vec<usize> = graph
            .edges
            .iter()
            .filter(|e| e.0 == 0)
            .map(|e| e.1)
            .collect();
        assert_eq!(from_zero, [1]);
    }
}
