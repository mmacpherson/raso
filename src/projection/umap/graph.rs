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

/// Construct the fuzzy simplicial set from a kNN graph.
///
/// McInnes et al. 2018, Algorithm 1.
pub fn fuzzy_simplicial_set(nn: &NnIndex, n_neighbors: usize) -> FuzzyGraph {
    let n = nn.indices.nrows();
    let target = (n_neighbors as f64).ln() / std::f64::consts::LN_2;

    let mut directed: HashMap<(usize, usize), f64> = HashMap::new();

    for i in 0..n {
        let rho = nn.distances[[i, 0]];
        let sigma = find_sigma(nn, i, rho, target);

        for j in 0..nn.indices.ncols() {
            let neighbor = nn.indices[[i, j]];
            let d = nn.distances[[i, j]];
            let weight = if d <= rho || sigma < 1e-10 {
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

fn find_sigma(nn: &NnIndex, i: usize, rho: f64, target: f64) -> f64 {
    let dists: Vec<f64> = (0..nn.indices.ncols())
        .map(|j| nn.distances[[i, j]])
        .collect();
    find_sigma_from_dists(&dists, rho, target)
}

pub(crate) fn find_sigma_from_dists(dists: &[f64], rho: f64, target: f64) -> f64 {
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
    mid.max(1e-10)
}

/// Agreement with umap-learn 0.6.0's `fuzzy_simplicial_set` on small fixed
/// datasets; fixture from tests/fixtures/generate/umap_graph.py.
///
/// raso's `n_neighbors` counts other points; umap-learn counts the point as its
/// own first neighbour. So raso at `k` keeps the neighbours umap-learn keeps at
/// `k + 1`, and the two graphs have the same edges. Their weights differ
/// slightly: raso's bandwidth search aims for log2(k) over its `k` neighbours,
/// umap-learn's for log2(k + 1) over the same points. With umap-learn's target
/// the weights agree to float32 rounding. At equal values the edges differ,
/// which documents the convention.
#[cfg(test)]
mod reference {
    use std::collections::{BTreeMap, HashMap};

    use ndarray::Array2;
    use serde_json::Value;

    use super::{find_sigma_from_dists, fuzzy_simplicial_set};
    use crate::projection::umap::distance::DistanceMetric;
    use crate::projection::umap::nn::knn_search;

    const FIXTURE: &str = include_str!("../../../tests/fixtures/umap/fuzzy_graph.json");

    /// umap-learn computes memberships in float32, and both libraries stop the
    /// bandwidth search once the membership sum is within 1e-5 of its target.
    /// With the same target the largest difference over the fixture cases is
    /// 6.1e-6 (`swiss_roll_240_k4`).
    const SAME_TARGET_TOLERANCE: f64 = 1e-5;

    /// Bound on the largest difference between raso's own weights and
    /// umap-learn's at `k + 1`, whose bandwidth target differs. It grows as `k`
    /// falls; measured: 0.0225 (`swiss_roll_240`, raso 14), 0.0243 (`blobs`,
    /// 14), 0.0589 (`s_curve`, 9) and 0.276 (`swiss_roll_240_k4`, 4).
    fn raso_bound(name: &str) -> f64 {
        match name {
            "swiss_roll_240" | "blobs" => 0.03,
            "s_curve" => 0.07,
            "swiss_roll_240_k4" => 0.3,
            other => panic!("no bound recorded for {other}"),
        }
    }

    type Edges = BTreeMap<(usize, usize), f64>;

    fn cases() -> Vec<Value> {
        let all: Value = serde_json::from_str(FIXTURE).unwrap();
        assert_eq!(all["packages"]["umap-learn"], "0.6.0");
        all["cases"].as_array().unwrap().clone()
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
            let rho = dists[0];
            let sigma = find_sigma_from_dists(&dists, rho, target);
            for (j, &d) in dists.iter().enumerate() {
                let w = if d <= rho || sigma < 1e-10 {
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
        for case in cases() {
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
            let (only, _) = compare(&raso_edges(&input(&case), k), &reference_edges(&case));
            assert!(only > 0, "{name}: the edge sets are equal");
        }
    }
}
