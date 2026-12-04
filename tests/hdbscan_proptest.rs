use std::collections::{HashMap, HashSet};

use ndarray::Array2;
use proptest::prelude::*;
use raso::cluster::hdbscan::{ClusterSelectionMethod, Hdbscan};

fn point_cloud_strategy(min_n: usize, max_n: usize) -> impl Strategy<Value = Array2<f64>> {
    prop::collection::vec((-20.0f64..20.0, -20.0f64..20.0), min_n..=max_n).prop_map(|pts| {
        let n = pts.len();
        let mut arr = Array2::zeros((n, 2));
        for (i, (x, y)) in pts.into_iter().enumerate() {
            arr[[i, 0]] = x;
            arr[[i, 1]] = y;
        }
        arr
    })
}

fn canonicalize_labels(labels: &[i32]) -> Vec<i32> {
    let mut map: HashMap<i32, i32> = HashMap::new();
    let mut next_id = 0i32;
    labels
        .iter()
        .map(|&l| {
            if l < 0 {
                -1
            } else {
                *map.entry(l).or_insert_with(|| {
                    let id = next_id;
                    next_id += 1;
                    id
                })
            }
        })
        .collect()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(40))]

    #[test]
    fn structural_invariants_hold(
        data in point_cloud_strategy(2, 24),
        min_cluster_size in 2usize..=6,
        allow_single in any::<bool>(),
        use_leaf in any::<bool>(),
    ) {
        let method = if use_leaf {
            ClusterSelectionMethod::Leaf
        } else {
            ClusterSelectionMethod::Eom
        };
        let res = Hdbscan::new()
            .min_cluster_size(min_cluster_size)
            .allow_single_cluster(allow_single)
            .cluster_selection_method(method)
            .fit(data.view())
            .unwrap();

        let n = data.nrows();
        prop_assert_eq!(res.labels().as_slice().unwrap().len(), n);
        prop_assert_eq!(res.probabilities().as_slice().unwrap().len(), n);

        let mut counts: HashMap<i32, usize> = HashMap::new();
        for (&label, &prob) in res.labels().as_slice().unwrap().iter().zip(res.probabilities().as_slice().unwrap()) {
            prop_assert!(prob.is_finite());
            prop_assert!((0.0..=1.0).contains(&prob));
            if label == -1 {
                prop_assert_eq!(prob, 0.0);
            } else {
                prop_assert!(label >= 0);
                *counts.entry(label).or_default() += 1;
            }
        }

        let unique: HashSet<i32> = counts.keys().copied().collect();
        prop_assert_eq!(res.cluster_persistence().as_slice().unwrap().len(), unique.len());
        for &pers in res.cluster_persistence().as_slice().unwrap() {
            prop_assert!(pers.is_finite());
            prop_assert!((0.0..=1.0).contains(&pers));
        }

        // Labels are contiguous 0..k
        for id in 0..unique.len() as i32 {
            prop_assert!(unique.contains(&id));
        }
        // When single-cluster selection is disallowed, never return 1 cluster
        if !allow_single {
            prop_assert_ne!(unique.len(), 1);
        }
        // Every non-noise cluster has at least min_cluster_size points
        for &count in counts.values() {
            prop_assert!(count >= min_cluster_size);
        }
    }

    #[test]
    fn epsilon_merge_is_monotone(
        data in point_cloud_strategy(6, 20),
        eps1 in 0.0f64..3.0,
        delta in 0.0f64..5.0,
    ) {
        let eps2 = eps1 + delta;
        let r1 = Hdbscan::new()
            .min_cluster_size(3)
            .cluster_selection_epsilon(eps1)
            .fit(data.view())
            .unwrap();
        let r2 = Hdbscan::new()
            .min_cluster_size(3)
            .cluster_selection_epsilon(eps2)
            .fit(data.view())
            .unwrap();
        let n1: HashSet<i32> = r1.labels().as_slice().unwrap().iter().copied().filter(|&l| l >= 0).collect();
        let n2: HashSet<i32> = r2.labels().as_slice().unwrap().iter().copied().filter(|&l| l >= 0).collect();
        prop_assert!(n2.len() <= n1.len());
    }

    #[test]
    fn euclidean_translation_invariance(
        data in point_cloud_strategy(6, 20),
        dx in -100.0f64..100.0,
        dy in -100.0f64..100.0,
    ) {
        let mut shifted = data.clone();
        for mut row in shifted.rows_mut() {
            row[0] += dx;
            row[1] += dy;
        }
        let r1 = Hdbscan::new().min_cluster_size(3).fit(data.view()).unwrap();
        let r2 = Hdbscan::new().min_cluster_size(3).fit(shifted.view()).unwrap();
        prop_assert_eq!(canonicalize_labels(r1.labels().as_slice().unwrap()), canonicalize_labels(r2.labels().as_slice().unwrap()));
    }

    #[test]
    fn euclidean_positive_scale_invariance(
        data in point_cloud_strategy(6, 20),
        scale in 0.25f64..10.0,
    ) {
        let scaled = &data * scale;
        let r1 = Hdbscan::new().min_cluster_size(3).fit(data.view()).unwrap();
        let r2 = Hdbscan::new().min_cluster_size(3).fit(scaled.view()).unwrap();
        prop_assert_eq!(canonicalize_labels(r1.labels().as_slice().unwrap()), canonicalize_labels(r2.labels().as_slice().unwrap()));
    }
}
