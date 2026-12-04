use std::collections::HashMap;

use super::condensed_tree::CondensedNode;

pub(crate) fn membership_probabilities(
    condensed_tree: &[CondensedNode],
    labels: &[i32],
    n_samples: usize,
    cluster_deaths: &[f64],
) -> Vec<f64> {
    if condensed_tree.is_empty() {
        return vec![0.0; n_samples];
    }

    let mut point_lambda: HashMap<usize, f64> = HashMap::new();
    for node in condensed_tree {
        if node.child_id < n_samples {
            point_lambda.insert(node.child_id, node.lambda_val);
        }
    }

    let mut probabilities = vec![0.0; n_samples];
    for i in 0..n_samples {
        // Noise (label -1) has probability 0.
        let Ok(label) = usize::try_from(labels[i]) else {
            continue;
        };
        if let Some(&lam) = point_lambda.get(&i) {
            let death = cluster_deaths.get(label).copied().unwrap_or(lam);
            probabilities[i] = if lam.is_infinite() || death == 0.0 {
                1.0
            } else if !death.is_finite() {
                0.0
            } else {
                (lam.min(death) / death).clamp(0.0, 1.0)
            };
        }
    }

    probabilities
}
