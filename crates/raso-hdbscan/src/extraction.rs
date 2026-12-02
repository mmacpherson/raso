use std::collections::{HashMap, HashSet, VecDeque};

use crate::condensed_tree::CondensedNode;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClusterSelectionMethod {
    /// Excess of Mass: maximizes total cluster stability across the tree.
    Eom,
    /// Leaf: selects the leaf-level clusters from the condensed tree.
    Leaf,
}

/// Returns (labels, persistence, cluster_birth_lambdas).
/// cluster_birth_lambdas[label] = birth lambda of the cluster assigned to that label.
pub fn extract_clusters(
    condensed_tree: &[CondensedNode],
    n_samples: usize,
    method: ClusterSelectionMethod,
    cluster_selection_epsilon: f64,
    allow_single_cluster: bool,
) -> (Vec<i32>, Vec<f64>, Vec<f64>) {
    if condensed_tree.is_empty() {
        return (vec![-1; n_samples], vec![], vec![]);
    }

    let mut all_clusters: HashSet<usize> = HashSet::new();
    for node in condensed_tree {
        all_clusters.insert(node.cluster_id);
        if node.child_id >= n_samples {
            all_clusters.insert(node.child_id);
        }
    }

    let child_clusters: HashSet<usize> = condensed_tree
        .iter()
        .filter(|n| n.child_id >= n_samples)
        .map(|n| n.child_id)
        .collect();
    let root = *all_clusters
        .iter()
        .find(|c| !child_clusters.contains(c))
        .unwrap();

    let mut parent_of: HashMap<usize, usize> = HashMap::new();
    let mut children_of: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut lambda_birth: HashMap<usize, f64> = HashMap::new();
    lambda_birth.insert(root, 0.0);

    for node in condensed_tree {
        if node.child_id >= n_samples {
            parent_of.insert(node.child_id, node.cluster_id);
            children_of
                .entry(node.cluster_id)
                .or_default()
                .push(node.child_id);
            lambda_birth.insert(node.child_id, node.lambda_val);
        }
    }

    // Stability = sum of (lambda - birth) * child_size for ALL entries in cluster
    let mut stability: HashMap<usize, f64> = HashMap::new();
    for &cluster in &all_clusters {
        let birth = *lambda_birth.get(&cluster).unwrap_or(&0.0);
        let stab: f64 = condensed_tree
            .iter()
            .filter(|n| n.cluster_id == cluster)
            .map(|n| (n.lambda_val - birth) * n.child_size as f64)
            .sum();
        stability.insert(cluster, stab);
    }

    let leaf_clusters: HashSet<usize> = all_clusters
        .iter()
        .filter(|c| !children_of.contains_key(c))
        .copied()
        .collect();

    let mut selected = match method {
        ClusterSelectionMethod::Eom => eom_select(
            root,
            &children_of,
            &leaf_clusters,
            &mut stability,
            allow_single_cluster,
        ),
        ClusterSelectionMethod::Leaf => {
            let mut s = leaf_clusters.clone();
            if !allow_single_cluster {
                s.remove(&root);
            }
            s
        }
    };

    if cluster_selection_epsilon > 0.0 {
        epsilon_merge(
            &mut selected,
            &lambda_birth,
            &children_of,
            &parent_of,
            cluster_selection_epsilon,
        );
    }

    assign_labels(
        condensed_tree,
        n_samples,
        &selected,
        &parent_of,
        &lambda_birth,
    )
}

fn eom_select(
    root: usize,
    children_of: &HashMap<usize, Vec<usize>>,
    leaf_clusters: &HashSet<usize>,
    stability: &mut HashMap<usize, f64>,
    allow_single_cluster: bool,
) -> HashSet<usize> {
    let mut selected = leaf_clusters.clone();

    // BFS from root, reversed → children processed before parents
    let mut order = Vec::new();
    let mut queue = VecDeque::new();
    queue.push_back(root);
    while let Some(node) = queue.pop_front() {
        order.push(node);
        if let Some(kids) = children_of.get(&node) {
            for &kid in kids {
                queue.push_back(kid);
            }
        }
    }
    order.reverse();

    for &cluster in &order {
        if leaf_clusters.contains(&cluster) {
            continue;
        }
        if let Some(kids) = children_of.get(&cluster) {
            let child_stability_sum: f64 =
                kids.iter().map(|k| *stability.get(k).unwrap_or(&0.0)).sum();
            let self_stability = *stability.get(&cluster).unwrap_or(&0.0);

            if self_stability > child_stability_sum {
                selected.insert(cluster);
                deselect_descendants(cluster, children_of, &mut selected);
            } else {
                stability.insert(cluster, child_stability_sum);
            }
        }
    }

    if !allow_single_cluster {
        selected.remove(&root);
    }

    selected
}

fn deselect_descendants(
    cluster: usize,
    children_of: &HashMap<usize, Vec<usize>>,
    selected: &mut HashSet<usize>,
) {
    if let Some(kids) = children_of.get(&cluster) {
        for &kid in kids {
            selected.remove(&kid);
            deselect_descendants(kid, children_of, selected);
        }
    }
}

fn epsilon_merge(
    selected: &mut HashSet<usize>,
    lambda_birth: &HashMap<usize, f64>,
    children_of: &HashMap<usize, Vec<usize>>,
    parent_of: &HashMap<usize, usize>,
    epsilon: f64,
) {
    let lambda_threshold = 1.0 / epsilon;
    let mut changed = true;
    while changed {
        changed = false;
        let current: Vec<usize> = selected.iter().copied().collect();
        for cluster in current {
            let birth = *lambda_birth.get(&cluster).unwrap_or(&0.0);
            if birth > lambda_threshold {
                if let Some(&parent) = parent_of.get(&cluster) {
                    if let Some(siblings) = children_of.get(&parent) {
                        if siblings.iter().all(|s| selected.contains(s)) {
                            for &s in siblings {
                                selected.remove(&s);
                            }
                            selected.insert(parent);
                            changed = true;
                        }
                    }
                }
            }
        }
    }
}

fn assign_labels(
    condensed_tree: &[CondensedNode],
    n_samples: usize,
    selected: &HashSet<usize>,
    parent_of: &HashMap<usize, usize>,
    lambda_birth: &HashMap<usize, f64>,
) -> (Vec<i32>, Vec<f64>, Vec<f64>) {
    if selected.is_empty() {
        return (vec![-1; n_samples], vec![], vec![]);
    }

    let mut selected_sorted: Vec<usize> = selected.iter().copied().collect();
    selected_sorted.sort();
    let label_map: HashMap<usize, i32> = selected_sorted
        .iter()
        .enumerate()
        .map(|(i, &c)| (c, i as i32))
        .collect();

    // For each cluster, find its nearest selected ancestor (or itself)
    let all_clusters: HashSet<usize> = {
        let mut s = HashSet::new();
        for node in condensed_tree {
            s.insert(node.cluster_id);
            if node.child_id >= n_samples {
                s.insert(node.child_id);
            }
        }
        s
    };

    let mut cluster_to_selected: HashMap<usize, usize> = HashMap::new();
    for &cluster in &all_clusters {
        let mut c = cluster;
        loop {
            if selected.contains(&c) {
                cluster_to_selected.insert(cluster, c);
                break;
            }
            if let Some(&p) = parent_of.get(&c) {
                c = p;
            } else {
                break;
            }
        }
    }

    let mut labels = vec![-1i32; n_samples];
    for node in condensed_tree {
        if node.child_id < n_samples {
            if let Some(&sel) = cluster_to_selected.get(&node.cluster_id) {
                labels[node.child_id] = label_map[&sel];
            }
        }
    }

    let births: Vec<f64> = selected_sorted
        .iter()
        .map(|&c| *lambda_birth.get(&c).unwrap_or(&0.0))
        .collect();

    let persistence: Vec<f64> = selected_sorted
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            let birth = births[i];
            let death = condensed_tree
                .iter()
                .filter(|n| n.cluster_id == c)
                .map(|n| n.lambda_val)
                .fold(0.0f64, |a, b| a.max(b));
            (death - birth).max(0.0)
        })
        .collect();

    (labels, persistence, births)
}
