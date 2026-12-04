use ndarray::{Array2, array};
use proptest::prelude::*;
use raso::projection::manifold::{Isomap, KnnGraph, ManifoldError, SpectralEmbedding};

fn distances(x: &Array2<f64>) -> Array2<f64> {
    Array2::from_shape_fn((x.nrows(), x.nrows()), |(i, j)| {
        (0..x.ncols()).fold(0.0_f64, |a, k| a.hypot(x[[i, k]] - x[[j, k]]))
    })
}
fn close(a: &Array2<f64>, b: &Array2<f64>, tol: f64) {
    assert_eq!(a.dim(), b.dim());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() < tol, "{x} != {y}");
    }
}

#[test]
fn knn_graph_excludes_self_symmetrizes_and_preserves_zero_distance_edges() {
    let x = array![[0.], [0.], [2.]];
    let graph = KnnGraph::from_data(x.view(), 1).unwrap();
    let a = graph.affinity();
    close(
        a,
        &array![[0., 1., 0.5], [1., 0., 0.], [0.5, 0., 0.]],
        1e-14,
    );
    let d = graph.shortest_paths().unwrap();
    close(&d, &array![[0., 0., 2.], [0., 0., 2.], [2., 2., 0.]], 1e-14);
}

#[test]
fn path_laplacian_has_known_spectrum_and_weighted_orthonormal_embedding() {
    // Analytic normalized path graph: eigenvalues 0, 1, 2.
    let a = array![[0., 1., 0.], [1., 0., 1.], [0., 1., 0.]];
    let model = SpectralEmbedding::new().n_components(2);
    let y = model.fit_transform_affinity(a.view()).unwrap();
    let model = model.fit_affinity(a.view()).unwrap();
    let evals = model.eigenvalues();
    assert!((evals[0] - 1.).abs() < 1e-12);
    assert!((evals[1] - 2.).abs() < 1e-12);
    let deg = [1., 2., 1.];
    for col in 0..2 {
        assert!((0..3).map(|i| deg[i] * y[[i, col]]).sum::<f64>().abs() < 1e-12);
        for other in 0..2 {
            let gram = (0..3)
                .map(|i| deg[i] * y[[i, col]] * y[[i, other]])
                .sum::<f64>();
            assert!((gram - if col == other { 1. } else { 0. }).abs() < 1e-12);
        }
        for i in 0..3 {
            let ly = (0..3)
                .map(|j| {
                    if i == j {
                        deg[i] * y[[i, col]]
                    } else {
                        -a[[i, j]] * y[[j, col]]
                    }
                })
                .sum::<f64>();
            assert!((ly - evals[col] * deg[i] * y[[i, col]]).abs() < 1e-12);
        }
    }
    let s = 1.0 / 2.0_f64.sqrt();
    close(
        model.normalized_laplacian(),
        &array![[1., -s, 0.], [-s, 1., -s], [0., -s, 1.]],
        1e-12,
    );
}

#[test]
fn spectral_affinity_matches_feature_knn_route() {
    let x = array![[0., 0.], [1., 0.], [2., 0.], [3., 1.], [4., 1.]];
    let graph = KnnGraph::from_data(x.view(), 2).unwrap();
    let a = SpectralEmbedding::new().n_neighbors(2).n_components(2);
    let b = SpectralEmbedding::new().n_components(2);
    let ya = a.fit_transform(x.view()).unwrap();
    let a = a.fit(x.view()).unwrap();
    let yb = b.fit_transform_affinity(graph.affinity().view()).unwrap();
    close(&ya, &yb, 1e-12);
    close(a.embedding(), &ya, 1e-12);
    close(a.affinity(), graph.affinity(), 1e-12);
}

#[test]
fn isomap_complete_grid_preserves_euclidean_distances() {
    // sklearn test_isomap_simple_grid uses this full-neighborhood contract.
    let x = Array2::from_shape_fn((9, 2), |(i, j)| {
        if j == 0 {
            (i / 3) as f64
        } else {
            (i % 3) as f64
        }
    });
    let model = Isomap::new().n_neighbors(8).n_components(2);
    let y = model.fit_transform(x.view()).unwrap();
    let model = model.fit(x.view()).unwrap();
    close(&distances(&x), &distances(&y), 1e-9);
    close(model.geodesic_distances(), &distances(&x), 1e-12);
    close(model.embedding(), &y, 1e-12);
    assert!(model.eigenvalues()[0] > 0.);
}

#[test]
fn isomap_follows_bent_path_not_euclidean_shortcuts() {
    // Zig-zag chain where k=1 union forms a connected path of lengths 1,2,3.
    let x = array![[0., 0.], [1., 0.], [1., 2.], [4., 2.]];
    // Each later point picks its predecessor, so the union is a path.
    let iso = Isomap::new().n_neighbors(1).n_components(1);
    let y = iso.fit_transform(x.view()).unwrap();
    let iso = iso.fit(x.view()).unwrap();
    let expected = array![
        [0., 1., 3., 6.],
        [1., 0., 2., 5.],
        [3., 2., 0., 3.],
        [6., 5., 3., 0.]
    ];
    close(iso.geodesic_distances(), &expected, 1e-12);
    close(&distances(&y), &expected, 1e-9);
}

#[test]
fn disconnected_graphs_are_explicit_errors() {
    let x = array![[0.], [1.], [10.], [11.]];
    assert!(matches!(
        Isomap::new().n_neighbors(1).fit_transform(x.view()),
        Err(ManifoldError::DisconnectedGraph)
    ));
    assert!(matches!(
        SpectralEmbedding::new()
            .n_neighbors(1)
            .fit_transform(x.view()),
        Err(ManifoldError::DisconnectedGraph)
    ));
    let affinity = array![[0., 1., 0.], [1., 0., 0.], [0., 0., 0.]];
    assert!(matches!(
        SpectralEmbedding::new()
            .n_components(1)
            .fit_transform_affinity(affinity.view()),
        Err(ManifoldError::DisconnectedGraph)
    ));
}

#[test]
fn duplicates_and_two_samples_are_supported() {
    let x = Array2::<f64>::zeros((4, 2));
    let y = Isomap::new()
        .n_neighbors(3)
        .n_components(2)
        .fit_transform(x.view())
        .unwrap();
    assert!(y.iter().all(|v| *v == 0.));
    let z = SpectralEmbedding::new()
        .n_neighbors(3)
        .fit_transform(x.view())
        .unwrap();
    assert!(z.iter().all(|v| v.is_finite()));
    let x = array![[0.], [2.]];
    let y = Isomap::new()
        .n_neighbors(1)
        .n_components(1)
        .fit_transform(x.view())
        .unwrap();
    assert!((distances(&y)[[0, 1]] - 2.).abs() < 1e-12);
    let y = SpectralEmbedding::new()
        .n_neighbors(1)
        .n_components(1)
        .fit_transform(x.view())
        .unwrap();
    assert!((y[[0, 0]].abs() - 1.0 / 2.0_f64.sqrt()).abs() < 1e-12);
}

#[test]
fn affinity_validation_rejects_nonsymmetric_negative_nonfinite_and_self_edges() {
    for a in [
        array![[0., 1.], [0., 0.]],
        array![[0., -1.], [-1., 0.]],
        array![[0., f64::NAN], [f64::NAN, 0.]],
        array![[1., 1.], [1., 0.]],
    ] {
        assert!(
            SpectralEmbedding::new()
                .n_components(1)
                .fit_transform_affinity(a.view())
                .is_err()
        );
    }
    assert!(
        SpectralEmbedding::new()
            .fit_transform_affinity(Array2::<f64>::zeros((3, 2)).view())
            .is_err()
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]
    #[test]
    fn isomap_complete_graph_isometry_and_permutation(
        pts in prop::collection::vec((-5.0f64..5.0,-5.0f64..5.0),3..10),
        offset in -100.0f64..100.0,
        scale in 0.1f64..10.0,
    ) {
        let n=pts.len();
        let x=Array2::from_shape_fn((n,2),|(i,j)|if j==0 {pts[i].0}else{pts[i].1});
        let transformed=Array2::from_shape_fn((n,2),|(i,j)| if j==0 {-x[[n-1-i,1]]*scale+offset}else{x[[n-1-i,0]]*scale-offset});
        let y=Isomap::new().n_neighbors(n-1).n_components(2).fit_transform(transformed.view()).unwrap();
        let dx=distances(&x); let dy=distances(&y);
        for i in 0..n {for j in 0..n {prop_assert!((dy[[i,j]]-scale*dx[[n-1-i,n-1-j]]).abs()<1e-7);}}
    }
    #[test]
    fn spectral_knn_translation_rotation_scale_invariance(
        gaps in prop::collection::vec(0.5f64..2.0,4..10),
        scale in 0.1f64..10.0,
        offset in -100.0f64..100.0,
    ) {
        let n=gaps.len(); let mut cumulative=0.;
        let x=Array2::from_shape_vec((n,1),gaps.iter().map(|v|{cumulative+=v;cumulative}).collect()).unwrap();
        let transformed=x.mapv(|v|-v*scale+offset);
        let a=KnnGraph::from_data(x.view(),2).unwrap();
        let b=KnnGraph::from_data(transformed.view(),2).unwrap();
        prop_assert_eq!(a.affinity(),b.affinity());
        let model=SpectralEmbedding::new().n_neighbors(2).n_components(2);
        if let Ok(y)=model.fit_transform(x.view()) {
            let model=model.fit(x.view()).unwrap();
            let vals=model.eigenvalues();
            prop_assert!(vals[0]>=-1e-10 && vals[0]<=vals[1] && vals[1]<=2.0+1e-10);
            prop_assert!(y.iter().all(|v|v.is_finite()));
        }
    }
}

#[test]
fn sklearn_nontrivial_spectral_and_isomap_differential_fixture() {
    // sklearn 1.9.1: spectral n_neighbors=3 includes self, hence our k=2.
    // Compare Gram entries to remove arbitrary eigenvector signs.
    let x = array![
        [0., 0.],
        [1., 0.1],
        [2., 0.5],
        [2.1, 1.5],
        [1.8, 2.8],
        [0.3, 3.]
    ];
    let s = SpectralEmbedding::new()
        .n_neighbors(2)
        .n_components(2)
        .fit_transform(x.view())
        .unwrap();
    let gram = s.dot(&s.t());
    for (i, j, expected) in [
        (0, 0, 0.24069216177159894),
        (0, 3, -0.17393257141746862),
        (1, 2, 0.003560083921688276),
        (5, 5, 0.240692161771599),
    ] {
        assert!((gram[[i, j]] - expected).abs() < 1e-10);
    }
    let model = Isomap::new().n_neighbors(2).n_components(2);
    let y = model.fit_transform(x.view()).unwrap();
    let model = model.fit(x.view()).unwrap();
    let gram = y.dot(&y.t());
    for (i, j, expected) in [
        (0, 0, 7.025044994158192),
        (0, 5, -7.228422396763984),
        (2, 4, -0.9785668594853831),
        (5, 5, 7.778371056410471),
    ] {
        assert!((gram[[i, j]] - expected).abs() < 1e-9);
    }
    let h = model.transform(array![[1., 1.], [0.5, 2.]].view()).unwrap();
    let cross = h.dot(&y.t());
    for (i, j, expected) in [
        (0, 0, 3.93861424335385),
        (0, 5, -4.185634093711508),
        (1, 0, -8.696313482730195),
        (1, 5, 8.742895035688438),
    ] {
        assert!((cross[[i, j]] - expected).abs() < 1e-9);
    }
}

#[test]
fn extreme_scale_graphs_preserve_topology_and_isomap_errors_when_spectrum_overflows() {
    let x = array![[0.], [1.], [3.], [6.]];
    let base = KnnGraph::from_data(x.view(), 2).unwrap();
    for scale in [1e-155, 1e155] {
        let scaled = x.mapv(|v| v * scale);
        let graph = KnnGraph::from_data(scaled.view(), 2).unwrap();
        close(graph.affinity(), base.affinity(), 1e-14);
        assert!(
            SpectralEmbedding::new()
                .n_neighbors(2)
                .fit_transform(scaled.view())
                .unwrap()
                .iter()
                .all(|v| v.is_finite())
        );
    }
    // Coordinates at 1e155 are finite but physical MDS eigenvalues are not.
    assert!(
        Isomap::new()
            .n_neighbors(2)
            .fit_transform(x.mapv(|v| v * 1e155).view())
            .is_err()
    );
    let tiny = x.mapv(|v| v * 1e-155);
    let model = Isomap::new().n_neighbors(2).n_components(1);
    let y = model.fit_transform(tiny.view()).unwrap();
    let model = model.fit(tiny.view()).unwrap();
    assert!((distances(&y)[[0, 3]] / 1e-155 - 6.).abs() < 1e-10);
    let h = model.transform(array![[2e-155], [4e-155]].view()).unwrap();
    assert!((distances(&h)[[0, 1]] / 1e-155 - 2.).abs() < 1e-10);
}

#[test]
fn connected_graph_shortest_path_overflow_is_a_numerical_error() {
    // Every Euclidean pair distance is finite, but opposite-corner graph paths
    // require 2e308 and cannot be represented.
    let x = array![[0., 0.], [1e308, 0.], [1e308, 1e308], [0., 1e308]];
    let graph = KnnGraph::from_data(x.view(), 2).unwrap();
    assert!(matches!(
        graph.shortest_paths(),
        Err(ManifoldError::NumericalOverflow)
    ));
}

#[test]
fn isomap_transform_does_not_reuse_rounded_subnormal_eigenvalues() {
    let x = array![[0.], [1.], [3.], [6.]].mapv(|v| v * 1e-162);
    let model = Isomap::new().n_neighbors(1).n_components(1);
    let y = model.fit_transform(x.view()).unwrap();
    let model = model.fit(x.view()).unwrap();
    let z = model.transform(x.view()).unwrap();
    for (a, b) in y.iter().zip(z.iter()) {
        assert!((a / 1e-162 - b / 1e-162).abs() < 1e-10);
    }
    assert!((distances(&z)[[0, 3]] / 1e-162 - 6.).abs() < 1e-10);
}

#[test]
fn spectral_affinity_symmetrised_within_relative_tolerance() {
    use raso::projection::SpectralEmbedding;
    let base = ndarray::array![
        [0.0, 1.0, 0.5, 0.2],
        [1.0, 0.0, 0.7, 0.1],
        [0.5, 0.7, 0.0, 0.9],
        [0.2, 0.1, 0.9, 0.0]
    ];
    for scale in [1e-200, 1.0, 1e200] {
        let symmetric = &base * scale;
        let mut rounding = symmetric.clone();
        rounding[[0, 1]] *= 1.0 + 1e-12;
        let exact = SpectralEmbedding::new().n_components(1);
        let nudged = SpectralEmbedding::new().n_components(1);
        let exact = exact.fit_affinity(symmetric.view()).unwrap();
        let nudged = nudged.fit_affinity(rounding.view()).unwrap();
        let stored = nudged.affinity();
        assert_eq!(
            stored[[0, 1]],
            stored[[1, 0]],
            "stored affinity is symmetrised"
        );
        let (e, f) = (exact.embedding(), nudged.embedding());
        let norm = e.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        for (x, y) in e.iter().zip(f.iter()) {
            assert!((x.abs() - y.abs()).abs() <= 1e-9 * norm);
        }
        let mut material = symmetric.clone();
        material[[0, 1]] *= 1.0 + 1e-6;
        assert!(matches!(
            SpectralEmbedding::new()
                .n_components(1)
                .fit_transform_affinity(material.view()),
            Err(raso::projection::manifold::ManifoldError::InvalidAffinity)
        ));
    }
}

#[test]
fn validation_and_refit_after_failure() {
    let x = array![[0.], [1.], [3.]];
    for k in [0, 3] {
        assert!(KnnGraph::from_data(x.view(), k).is_err());
    }
    for d in [0, 3] {
        assert!(
            SpectralEmbedding::new()
                .n_neighbors(2)
                .n_components(d)
                .fit_transform(x.view())
                .is_err()
        );
    }
    assert!(
        Isomap::new()
            .n_neighbors(2)
            .n_components(0)
            .fit_transform(x.view())
            .is_err()
    );
    assert!(KnnGraph::from_data(Array2::<f64>::zeros((0, 2)).view(), 1).is_err());
    assert!(KnnGraph::from_data(Array2::<f64>::zeros((3, 0)).view(), 1).is_err());
    let bad = array![[0.], [f64::NAN], [2.]];
    assert!(KnnGraph::from_data(bad.view(), 1).is_err());
    let huge = array![[-f64::MAX], [f64::MAX]];
    assert!(KnnGraph::from_data(huge.view(), 1).is_err());
    // After a failed fit the earlier model is untouched and the parameters
    // still fit as before.
    let s = SpectralEmbedding::new().n_neighbors(2).n_components(1);
    let first = s.fit(x.view()).unwrap();
    let prev = first.embedding().clone();
    assert!(s.fit(bad.view()).is_err());
    close(first.embedding(), &prev, 1e-14);
    close(s.fit(x.view()).unwrap().embedding(), &prev, 1e-14);
    let iso = Isomap::new().n_neighbors(2).n_components(1);
    let first = iso.fit(x.view()).unwrap();
    let prev = first.embedding().clone();
    assert!(iso.fit(bad.view()).is_err());
    close(first.embedding(), &prev, 1e-14);
    close(iso.fit(x.view()).unwrap().embedding(), &prev, 1e-14);
}

#[test]
fn isomap_heldout_transform_matches_line_geometry_and_training_projection() {
    let x = array![[0.], [1.], [3.], [6.]];
    let params = Isomap::new().n_neighbors(2).n_components(1);
    let y = params.fit_transform(x.view()).unwrap();
    let model = params.fit(x.view()).unwrap();
    close(&model.transform(x.view()).unwrap(), &y, 1e-9);
    let held = array![[2.], [4.]];
    let projected = model.transform(held.view()).unwrap();
    assert!((distances(&projected)[[0, 1]] - 2.).abs() < 1e-9);
    // Coordinates live in the training model's mean-centered frame (mean=2.5).
    assert!((projected[[0, 0]].abs() - 0.5).abs() < 1e-9);
    assert!((projected[[1, 0]].abs() - 1.5).abs() < 1e-9);
    assert!(model.transform(array![[1., 2.]].view()).is_err());
    assert!(model.transform(array![[f64::NAN]].view()).is_err());
    assert_eq!(
        model
            .transform(Array2::<f64>::zeros((0, 1)).view())
            .unwrap()
            .dim(),
        (0, 1)
    );
}

#[test]
fn isomap_transform_uses_fitted_shape_and_neighbors_after_builder_changes() {
    let x = array![[0.], [1.], [3.], [6.]];
    let params = Isomap::new().n_neighbors(1).n_components(1);
    let y = params.fit_transform(x.view()).unwrap();
    let model = params.fit(x.view()).unwrap();
    let changed = params.n_components(20);
    assert!(changed.fit(x.view()).is_err());
    close(&model.transform(x.view()).unwrap(), &y, 1e-12);
    let changed = changed.n_neighbors(0);
    assert!(changed.fit(x.view()).is_err());
    close(&model.transform(x.view()).unwrap(), &y, 1e-12);
}
