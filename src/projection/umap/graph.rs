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
