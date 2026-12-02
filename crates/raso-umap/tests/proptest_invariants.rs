use ndarray::Array2;
use proptest::prelude::*;
use raso_umap::Umap;
use raso_umap::distance::DistanceMetric;
use raso_umap::graph::fuzzy_simplicial_set;
use raso_umap::nn::knn_search;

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
    fn fuzzy_graph_is_bounded_and_loopless(
        data in point_cloud_strategy(5, 18),
    ) {
        let n = data.nrows();
        let k = (n - 1).min(4);
        let nn = knn_search(data.view(), k, DistanceMetric::Euclidean);
        let graph = fuzzy_simplicial_set(&nn, k);

        prop_assert_eq!(graph.n_vertices, n);
        for &(i, j, w) in &graph.edges {
            prop_assert_ne!(i, j);
            prop_assert!(w.is_finite());
            prop_assert!((0.0..=1.0 + 1e-12).contains(&w));
        }
    }

    #[test]
    fn umap_fit_transform_is_finite_and_deterministic(
        data in point_cloud_strategy(5, 16),
        seed in any::<u64>(),
    ) {
        let k = (data.nrows() - 1).min(4);
        let e1 = Umap::new()
            .n_neighbors(k)
            .n_components(2)
            .n_epochs(20)
            .random_state(seed)
            .fit_transform(data.view())
            .unwrap();
        let e2 = Umap::new()
            .n_neighbors(k)
            .n_components(2)
            .n_epochs(20)
            .random_state(seed)
            .fit_transform(data.view())
            .unwrap();

        prop_assert_eq!(e1.shape(), &[data.nrows(), 2]);
        prop_assert!(e1.iter().all(|v| v.is_finite()));
        prop_assert_eq!(e1, e2);
    }
}
