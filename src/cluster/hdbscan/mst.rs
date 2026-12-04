use ndarray::{Array1, Array2};

#[derive(Debug, Clone)]
pub(crate) struct MstEdge {
    pub from: usize,
    pub to: usize,
    pub weight: f64,
}

/// Build a minimum spanning tree over the mutual reachability graph.
///
/// Mutual reachability distance between points i and j:
///   mrd(i, j) = max(core_dist[i], core_dist[j], dist(i, j))
///
/// Uses Prim's algorithm — O(n²) but cache-friendly for dense distance matrices.
pub(crate) fn minimum_spanning_tree(
    distance_matrix: &Array2<f64>,
    core_distances: &Array1<f64>,
) -> Vec<MstEdge> {
    let n = distance_matrix.nrows();
    if n <= 1 {
        return vec![];
    }

    let mut in_tree = vec![false; n];
    let mut min_dist = vec![f64::INFINITY; n];
    let mut min_from = vec![0usize; n];
    let mut edges = Vec::with_capacity(n - 1);

    in_tree[0] = true;
    for (j, slot) in min_dist.iter_mut().enumerate().skip(1) {
        *slot = mutual_reachability(0, j, distance_matrix, core_distances);
    }

    for _ in 0..(n - 1) {
        let mut best: Option<usize> = None;
        let mut best_dist = f64::INFINITY;
        for j in 0..n {
            if !in_tree[j] && (best.is_none() || min_dist[j] < best_dist) {
                best_dist = min_dist[j];
                best = Some(j);
            }
        }
        let best = best.expect("unvisited vertex must exist during MST construction");

        in_tree[best] = true;
        edges.push(MstEdge {
            from: min_from[best],
            to: best,
            weight: best_dist,
        });

        for j in 0..n {
            if !in_tree[j] {
                let mrd = mutual_reachability(best, j, distance_matrix, core_distances);
                if mrd < min_dist[j] {
                    min_dist[j] = mrd;
                    min_from[j] = best;
                }
            }
        }
    }

    edges.sort_by(|a, b| {
        a.weight
            .partial_cmp(&b.weight)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    edges
}

fn mutual_reachability(i: usize, j: usize, dist: &Array2<f64>, core: &Array1<f64>) -> f64 {
    dist[[i, j]].max(core[i]).max(core[j])
}
