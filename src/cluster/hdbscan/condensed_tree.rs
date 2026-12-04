use std::collections::HashMap;

use super::mst::MstEdge;

#[derive(Debug, Clone)]
pub(crate) struct CondensedNode {
    pub cluster_id: usize,
    pub child_id: usize,
    /// 1/distance at which this split occurred
    pub lambda_val: f64,
    pub child_size: usize,
}

struct HierNode {
    left: usize,
    right: usize,
    distance: f64,
    size: usize,
}

/// Build a condensed tree from the MST's single-linkage dendrogram.
///
/// Processes MST edges in weight order to build the hierarchy, then walks
/// it top-down: splits with both sides >= min_cluster_size create new
/// clusters; smaller sides have their points "fall out" of the parent.
pub(crate) fn build_condensed_tree(
    mst_edges: &[MstEdge],
    n_samples: usize,
    min_cluster_size: usize,
) -> Vec<CondensedNode> {
    if n_samples <= 1 || mst_edges.is_empty() {
        return vec![];
    }

    let n = n_samples;

    let mut sorted_edges = mst_edges.to_vec();
    sorted_edges.sort_by(|a, b| {
        a.weight
            .partial_cmp(&b.weight)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // Build single-linkage hierarchy via union-find
    let mut uf_parent: Vec<usize> = (0..n).collect();
    let mut uf_size = vec![1usize; n];
    let mut cluster_map: Vec<usize> = (0..n).collect();
    let mut hierarchy: Vec<HierNode> = Vec::with_capacity(n - 1);

    for edge in &sorted_edges {
        let ra = uf_find(&mut uf_parent, edge.from);
        let rb = uf_find(&mut uf_parent, edge.to);
        if ra == rb {
            continue;
        }

        let left_id = cluster_map[ra];
        let right_id = cluster_map[rb];
        let new_size = uf_size[ra] + uf_size[rb];
        let new_cluster = n + hierarchy.len();

        hierarchy.push(HierNode {
            left: left_id,
            right: right_id,
            distance: edge.weight,
            size: new_size,
        });

        let (winner, loser) = if uf_size[ra] >= uf_size[rb] {
            (ra, rb)
        } else {
            (rb, ra)
        };
        uf_parent[loser] = winner;
        uf_size[winner] = new_size;
        cluster_map[winner] = new_cluster;
    }

    if hierarchy.is_empty() {
        return vec![];
    }

    let root = n + hierarchy.len() - 1;
    let mut condensed = Vec::new();
    let mut relabel: HashMap<usize, usize> = HashMap::new();
    let mut next_label = n;
    relabel.insert(root, next_label);
    next_label += 1;

    let mut stack = vec![root];

    while let Some(node) = stack.pop() {
        if node < n {
            continue;
        }
        let h = &hierarchy[node - n];
        let lambda_val = if h.distance > 0.0 {
            1.0 / h.distance
        } else {
            f64::INFINITY
        };

        let left = h.left;
        let right = h.right;
        let left_size = node_size(left, &hierarchy, n);
        let right_size = node_size(right, &hierarchy, n);
        let current_cluster = relabel[&node];

        match (
            left_size >= min_cluster_size,
            right_size >= min_cluster_size,
        ) {
            (true, true) => {
                let left_label = next_label;
                condensed.push(CondensedNode {
                    cluster_id: current_cluster,
                    child_id: left_label,
                    lambda_val,
                    child_size: left_size,
                });
                relabel.insert(left, left_label);
                next_label += 1;

                let right_label = next_label;
                condensed.push(CondensedNode {
                    cluster_id: current_cluster,
                    child_id: right_label,
                    lambda_val,
                    child_size: right_size,
                });
                relabel.insert(right, right_label);
                next_label += 1;

                if left >= n {
                    stack.push(left);
                }
                if right >= n {
                    stack.push(right);
                }
            }
            (true, false) => {
                let mut pts = Vec::new();
                collect_points(right, &hierarchy, n, &mut pts);
                for pt in pts {
                    condensed.push(CondensedNode {
                        cluster_id: current_cluster,
                        child_id: pt,
                        lambda_val,
                        child_size: 1,
                    });
                }
                relabel.insert(left, current_cluster);
                if left >= n {
                    stack.push(left);
                }
            }
            (false, true) => {
                let mut pts = Vec::new();
                collect_points(left, &hierarchy, n, &mut pts);
                for pt in pts {
                    condensed.push(CondensedNode {
                        cluster_id: current_cluster,
                        child_id: pt,
                        lambda_val,
                        child_size: 1,
                    });
                }
                relabel.insert(right, current_cluster);
                if right >= n {
                    stack.push(right);
                }
            }
            (false, false) => {
                let mut pts = Vec::new();
                collect_points(left, &hierarchy, n, &mut pts);
                collect_points(right, &hierarchy, n, &mut pts);
                for pt in pts {
                    condensed.push(CondensedNode {
                        cluster_id: current_cluster,
                        child_id: pt,
                        lambda_val,
                        child_size: 1,
                    });
                }
            }
        }
    }

    condensed
}

fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn node_size(node: usize, hierarchy: &[HierNode], n: usize) -> usize {
    if node < n {
        1
    } else {
        hierarchy[node - n].size
    }
}

fn collect_points(node: usize, hierarchy: &[HierNode], n: usize, out: &mut Vec<usize>) {
    if node < n {
        out.push(node);
    } else {
        let h = &hierarchy[node - n];
        collect_points(h.left, hierarchy, n, out);
        collect_points(h.right, hierarchy, n, out);
    }
}
