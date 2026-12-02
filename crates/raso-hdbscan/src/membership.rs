use std::collections::HashMap;

use crate::condensed_tree::CondensedNode;

pub fn membership_probabilities(
    condensed_tree: &[CondensedNode],
    labels: &[i32],
    n_samples: usize,
    cluster_births: &[f64],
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

    // Max lambda per label (from point lambdas)
    let mut label_max: HashMap<i32, f64> = HashMap::new();
    for (i, &label) in labels.iter().enumerate().take(n_samples) {
        if label >= 0 {
            if let Some(&lam) = point_lambda.get(&i) {
                let max = label_max.entry(label).or_insert(f64::NEG_INFINITY);
                if lam > *max {
                    *max = lam;
                }
            }
        }
    }

    let mut probabilities = vec![0.0; n_samples];
    for i in 0..n_samples {
        let label = labels[i];
        if label < 0 {
            continue;
        }
        if let Some(&lam) = point_lambda.get(&i) {
            let birth = cluster_births.get(label as usize).copied().unwrap_or(0.0);
            let max_l = label_max.get(&label).copied().unwrap_or(lam);
            let range = max_l - birth;
            probabilities[i] = if range > 0.0 {
                ((lam - birth) / range).clamp(0.0, 1.0)
            } else {
                1.0
            };
        }
    }

    probabilities
}
