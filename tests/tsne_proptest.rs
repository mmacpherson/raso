use ndarray::Array2;
use proptest::prelude::*;
use raso::__internal::joint_probabilities;
use raso::projection::tsne::{DistanceMetric, Tsne};

fn point_cloud_strategy(min_n: usize, max_n: usize) -> impl Strategy<Value = Array2<f64>> {
    prop::collection::vec(
        (-10.0f64..10.0, -10.0f64..10.0, -10.0f64..10.0),
        min_n..=max_n,
    )
    .prop_map(|pts| {
        let n = pts.len();
        let mut arr = Array2::zeros((n, 3));
        for (i, (x, y, z)) in pts.into_iter().enumerate() {
            arr[[i, 0]] = x;
            arr[[i, 1]] = y;
            arr[[i, 2]] = z;
        }
        arr
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(25))]

    #[test]
    fn joint_probabilities_invariants(data in point_cloud_strategy(4, 16)) {
        let n = data.nrows();
        let perp = ((n as f64) - 1.0).clamp(1.0, 5.0);
        let p = joint_probabilities(data.view(), perp, DistanceMetric::Euclidean);

        prop_assert_eq!(p.shape(), &[n, n]);
        let sum: f64 = p.iter().sum();
        prop_assert!((sum - 1.0).abs() < 1e-6);
        for i in 0..n {
            prop_assert_eq!(p[[i, i]], 0.0);
            for j in 0..n {
                prop_assert!(p[[i, j]].is_finite() && p[[i, j]] >= 0.0);
                prop_assert!((p[[i, j]] - p[[j, i]]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn tsne_fit_transform_is_finite_and_deterministic(
        data in point_cloud_strategy(5, 14),
        seed in any::<u64>(),
    ) {
        let perp = ((data.nrows() as f64) - 1.0).clamp(1.0, 4.0);
        let e1 = Tsne::new()
            .perplexity(perp)
            .n_iter(30)
            .random_state(seed)
            .fit_transform(data.view())
            .unwrap();
        let e2 = Tsne::new()
            .perplexity(perp)
            .n_iter(30)
            .random_state(seed)
            .fit_transform(data.view())
            .unwrap();

        prop_assert_eq!(e1.shape(), &[data.nrows(), 2]);
        prop_assert!(e1.iter().all(|v| v.is_finite()));
        prop_assert_eq!(e1, e2);
    }
}
