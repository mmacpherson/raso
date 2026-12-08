mod umap_helpers;

use ndarray::{Array2, array};
use raso::projection::umap::{DistanceMetric, Umap, UmapError, UmapInit};
use std::ops::ControlFlow;
use umap_helpers::*;

// ── Validation ───────────────────────────────────────────────────────

#[test]
fn empty_input_returns_error() {
    let data = Array2::<f64>::zeros((0, 5));
    let result = Umap::new().fit_transform(data.view());
    assert!(matches!(result, Err(UmapError::EmptyInput)));
}

#[test]
fn zero_features_returns_error() {
    let data = Array2::<f64>::zeros((10, 0));
    let result = Umap::new().fit_transform(data.view());
    assert!(matches!(result, Err(UmapError::ZeroFeatures)));
}

#[test]
fn zero_neighbors_returns_error() {
    let data = array![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    assert!(matches!(
        Umap::new().n_neighbors(0).fit(data.view()),
        Err(UmapError::InvalidNeighbors(0))
    ));
    assert!(matches!(
        Umap::new().n_neighbors(0).fit_transform(data.view()),
        Err(UmapError::InvalidNeighbors(0))
    ));
}

#[test]
fn too_many_neighbors_returns_error() {
    let data = Array2::<f64>::zeros((5, 2));
    let result = Umap::new().n_neighbors(10).fit_transform(data.view());
    assert!(matches!(result, Err(UmapError::TooManyNeighbors { .. })));
}

#[test]
fn negative_min_dist_returns_error() {
    let data = Array2::<f64>::zeros((20, 2));
    let result = Umap::new().min_dist(-0.1).fit_transform(data.view());
    assert!(matches!(result, Err(UmapError::InvalidMinDist(_))));
}

#[test]
fn zero_components_returns_error() {
    let data = Array2::<f64>::zeros((20, 2));
    let result = Umap::new().n_components(0).fit_transform(data.view());
    assert!(matches!(result, Err(UmapError::InvalidComponents(_))));
}

// ── Output shape ─────────────────────────────────────────────────────

#[test]
fn output_shape_matches_parameters() {
    let data = make_high_dim(50, 20, 42);
    let embedding = Umap::new()
        .n_components(2)
        .n_neighbors(10)
        .random_state(42)
        .fit_transform(data.view())
        .unwrap();
    assert_eq!(embedding.shape(), &[50, 2]);
}

#[test]
fn output_3d() {
    let data = make_high_dim(50, 10, 42);
    let embedding = Umap::new()
        .n_components(3)
        .n_neighbors(10)
        .random_state(42)
        .fit_transform(data.view())
        .unwrap();
    assert_eq!(embedding.shape(), &[50, 3]);
}

#[test]
fn output_1d() {
    let data = make_high_dim(50, 10, 42);
    let embedding = Umap::new()
        .n_components(1)
        .n_neighbors(10)
        .random_state(42)
        .fit_transform(data.view())
        .unwrap();
    assert_eq!(embedding.shape(), &[50, 1]);
}

// ── Determinism ──────────────────────────────────────────────────────

#[test]
fn deterministic_with_same_seed() {
    let data = make_high_dim(80, 10, 99);
    let e1 = Umap::new()
        .random_state(42)
        .n_neighbors(10)
        .fit_transform(data.view())
        .unwrap();
    let e2 = Umap::new()
        .random_state(42)
        .n_neighbors(10)
        .fit_transform(data.view())
        .unwrap();
    assert_eq!(e1, e2);
}

#[test]
fn different_seeds_give_different_results() {
    let data = make_high_dim(80, 10, 99);
    let e1 = Umap::new()
        .random_state(1)
        .n_neighbors(10)
        .fit_transform(data.view())
        .unwrap();
    let e2 = Umap::new()
        .random_state(2)
        .n_neighbors(10)
        .fit_transform(data.view())
        .unwrap();
    assert_ne!(e1, e2);
}

// ── Initialisation ───────────────────────────────────────────────────

#[test]
fn spectral_is_default_and_random_is_selectable() {
    let (data, labels) = make_blobs(40, &[[0.0, 0.0], [8.0, 8.0], [16.0, 0.0]], 0.8, 5);
    let fit = |model: Umap| {
        model
            .n_neighbors(10)
            .random_state(3)
            .fit_transform(data.view())
            .unwrap()
    };
    let default = fit(Umap::new());
    let spectral = fit(Umap::new().init(UmapInit::Spectral));
    let random = fit(Umap::new().init(UmapInit::Random));
    assert_eq!(default, spectral);
    assert_ne!(spectral, random);
    for e in [&spectral, &random] {
        assert!(e.iter().all(|v| v.is_finite()));
        assert!(cluster_separation_ratio(e.view(), &labels) > 1.5);
    }
}

#[test]
fn disconnected_graph_falls_back_to_multi_component_layout() {
    // Tight, distant blobs with few neighbours give a fuzzy graph with one
    // component per blob (six > 2 * n_components, so the component
    // centroids are themselves laid out spectrally), plus a two-point blob
    // too small for its own spectral layout.
    let centers: Vec<[f64; 2]> = (0..6)
        .map(|i| [30.0 * i as f64, 15.0 * (i % 2) as f64])
        .collect();
    let (mut data, mut labels) = make_blobs(20, &centers, 0.3, 11);
    let extra = array![[500.0, 500.0], [500.2, 500.1]];
    data.append(ndarray::Axis(0), extra.view()).unwrap();
    labels.extend([6, 6]);
    for seed in 0..3 {
        let e = Umap::new()
            .n_neighbors(4)
            .random_state(seed)
            .fit_transform(data.view())
            .unwrap();
        assert!(e.iter().all(|v| v.is_finite()));
        assert!(cluster_separation_ratio(e.view(), &labels) > 1.5);
    }
}

#[test]
fn spectral_init_handles_n_components_at_sample_limit() {
    // n_samples == n_components + 1 takes umap-learn's dense-eigh branch.
    let data = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
    let e = Umap::new()
        .n_neighbors(2)
        .n_components(2)
        .random_state(0)
        .fit_transform(data.view())
        .unwrap();
    assert!(e.iter().all(|v| v.is_finite()));
}

// ── Cluster preservation: blobs ──────────────────────────────────────

#[test]
fn blobs_preserved_in_embedding() {
    let centers = [[0.0, 0.0], [10.0, 10.0], [20.0, 0.0]];
    let (data, labels) = make_blobs(50, &centers, 0.5, 42);

    let embedding = Umap::new()
        .n_neighbors(10)
        .random_state(42)
        .fit_transform(data.view())
        .unwrap();

    let ratio = cluster_separation_ratio(embedding.view(), &labels);
    assert!(
        ratio > 1.5,
        "clusters should be well-separated in embedding, got ratio {ratio}"
    );
}

#[test]
fn blobs_trustworthiness_above_threshold() {
    let centers = [[0.0, 0.0], [10.0, 10.0], [20.0, 0.0]];
    let (data, _) = make_blobs(50, &centers, 0.5, 42);

    let embedding = Umap::new()
        .n_neighbors(10)
        .random_state(42)
        .fit_transform(data.view())
        .unwrap();

    let tw = trustworthiness(data.view(), embedding.view(), 10);
    assert!(
        tw > 0.85,
        "trustworthiness should be > 0.85 for well-separated blobs, got {tw}"
    );
}

// ── Non-linear structure: moons ──────────────────────────────────────

#[test]
fn moons_separated() {
    let (data, labels) = make_moons(100, 0.05, 42);

    let embedding = Umap::new()
        .n_neighbors(10)
        .random_state(42)
        .fit_transform(data.view())
        .unwrap();

    let ratio = cluster_separation_ratio(embedding.view(), &labels);
    assert!(
        ratio > 1.2,
        "moons should be separable in embedding, got ratio {ratio}"
    );
}

// ── Non-linear structure: circles ────────────────────────────────────

#[test]
fn circles_separated() {
    let (data, labels) = make_circles(75, 0.03, 0.3, 42);

    let embedding = Umap::new()
        .n_neighbors(10)
        .random_state(42)
        .fit_transform(data.view())
        .unwrap();

    let ratio = cluster_separation_ratio(embedding.view(), &labels);
    assert!(
        ratio > 1.2,
        "concentric circles should be separable, got ratio {ratio}"
    );
}

// ── Swiss roll (3D manifold) ─────────────────────────────────────────

#[test]
fn swiss_roll_preserves_local_structure() {
    let (data, _) = make_swiss_roll(200, 0.5, 42);

    let embedding = Umap::new()
        .n_neighbors(15)
        .random_state(42)
        .fit_transform(data.view())
        .unwrap();

    assert_eq!(embedding.shape(), &[200, 2]);
    let tw = trustworthiness(data.view(), embedding.view(), 10);
    assert!(
        tw > 0.75,
        "swiss roll trustworthiness should be > 0.75, got {tw}"
    );
}

// ── High-dimensional data ────────────────────────────────────────────

#[test]
fn high_dimensional_blobs_separable() {
    let (data, labels) = make_high_dim_blobs(30, 4, 50, 8.0, 42);

    let embedding = Umap::new()
        .n_neighbors(10)
        .random_state(42)
        .fit_transform(data.view())
        .unwrap();

    assert_eq!(embedding.shape(), &[120, 2]);
    let ratio = cluster_separation_ratio(embedding.view(), &labels);
    assert!(
        ratio > 1.5,
        "high-dim blobs should be separable in 2D, got ratio {ratio}"
    );
}

// ── Distance metrics ─────────────────────────────────────────────────

#[test]
fn cosine_metric_separates_blobs() {
    // Use angularly distinct non-origin centers so cosine angles are well-defined.
    let centers = [[10.0, 0.0], [0.0, 10.0], [-10.0, 0.0]];
    let (data, labels) = make_blobs(40, &centers, 0.5, 42);

    let embedding = Umap::new()
        .n_neighbors(10)
        .metric(DistanceMetric::Cosine)
        .random_state(42)
        .fit_transform(data.view())
        .unwrap();

    let ratio = cluster_separation_ratio(embedding.view(), &labels);
    assert!(
        ratio > 1.5,
        "cosine metric should produce separable embedding, got ratio {ratio}"
    );
}

#[test]
fn manhattan_metric_separates_blobs() {
    let centers = [[0.0, 0.0], [10.0, 10.0], [20.0, 0.0]];
    let (data, labels) = make_blobs(40, &centers, 0.5, 42);

    let embedding = Umap::new()
        .n_neighbors(10)
        .metric(DistanceMetric::Manhattan)
        .random_state(42)
        .fit_transform(data.view())
        .unwrap();

    let ratio = cluster_separation_ratio(embedding.view(), &labels);
    assert!(
        ratio > 1.0,
        "manhattan metric should produce separable embedding"
    );
}

// ── Parameter sensitivity ────────────────────────────────────────────

#[test]
fn larger_min_dist_spreads_clusters() {
    let centers = [[0.0, 0.0], [10.0, 10.0]];
    let (data, _) = make_blobs(50, &centers, 0.5, 42);

    let tight = Umap::new()
        .n_neighbors(10)
        .min_dist(0.01)
        .random_state(42)
        .fit_transform(data.view())
        .unwrap();

    let spread = Umap::new()
        .n_neighbors(10)
        .min_dist(0.99)
        .random_state(42)
        .fit_transform(data.view())
        .unwrap();

    let labels: Vec<usize> = (0..100).map(|i| if i < 50 { 0 } else { 1 }).collect();
    let intra_tight = mean_intra_cluster_distance(tight.view(), &labels);
    let intra_spread = mean_intra_cluster_distance(spread.view(), &labels);

    assert!(
        intra_spread > intra_tight,
        "larger min_dist should produce more spread-out points: tight={intra_tight}, spread={intra_spread}"
    );
}

#[test]
fn more_neighbors_smoother_embedding() {
    let (data, labels) = make_moons(100, 0.05, 42);

    let few = Umap::new()
        .n_neighbors(5)
        .random_state(42)
        .fit_transform(data.view())
        .unwrap();

    let many = Umap::new()
        .n_neighbors(30)
        .random_state(42)
        .fit_transform(data.view())
        .unwrap();

    assert_eq!(few.shape(), &[200, 2]);
    assert_eq!(many.shape(), &[200, 2]);
    assert!(few.iter().all(|v| v.is_finite()));
    assert!(many.iter().all(|v| v.is_finite()));
    assert_ne!(few, many);
    assert!(cluster_separation_ratio(few.view(), &labels) > 1.2);
    assert!(cluster_separation_ratio(many.view(), &labels) > 1.2);
}

// ── Fit then transform ───────────────────────────────────────────────

#[test]
fn transform_wrong_dimensions_returns_error() {
    let data = make_high_dim(50, 10, 42);
    let model = Umap::new().n_neighbors(10).random_state(42);
    let model = model.fit(data.view()).unwrap();

    let bad = make_high_dim(5, 20, 99);
    let result = model.transform(bad.view());
    assert!(matches!(result, Err(UmapError::FeatureMismatch { .. })));
}

#[test]
fn transform_new_points_near_training() {
    let centers = [[0.0, 0.0], [10.0, 10.0]];
    let (train, _) = make_blobs(50, &centers, 0.5, 42);

    let model = Umap::new().n_neighbors(10).random_state(42);
    let model = model.fit(train.view()).unwrap();
    let train_emb = model.embedding();

    let (test, test_labels) = make_blobs(10, &centers, 0.5, 99);
    let test_emb = model.transform(test.view()).unwrap();
    assert_eq!(test_emb.shape(), &[20, 2]);
    assert!(test_emb.iter().all(|v| v.is_finite()));

    // Verify each transformed point lands closer to its own training cluster centroid
    let c0 = [
        (0..50).map(|i| train_emb[[i, 0]]).sum::<f64>() / 50.0,
        (0..50).map(|i| train_emb[[i, 1]]).sum::<f64>() / 50.0,
    ];
    let c1 = [
        (50..100).map(|i| train_emb[[i, 0]]).sum::<f64>() / 50.0,
        (50..100).map(|i| train_emb[[i, 1]]).sum::<f64>() / 50.0,
    ];
    for i in 0..20 {
        let p = [test_emb[[i, 0]], test_emb[[i, 1]]];
        let d0 = (p[0] - c0[0]).hypot(p[1] - c0[1]);
        let d1 = (p[0] - c1[0]).hypot(p[1] - c1[1]);
        if test_labels[i] == 0 {
            assert!(
                d0 < d1,
                "test point {i} (cluster 0) closer to c1: d0={d0}, d1={d1}"
            );
        } else {
            assert!(
                d1 < d0,
                "test point {i} (cluster 1) closer to c0: d0={d0}, d1={d1}"
            );
        }
    }
    assert!(cluster_separation_ratio(test_emb.view(), &test_labels) > 1.5);
}

// ── Edge cases ───────────────────────────────────────────────────────

#[test]
fn minimum_viable_input() {
    let data = array![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    let result = Umap::new()
        .n_neighbors(2)
        .random_state(42)
        .fit_transform(data.view());
    assert!(result.is_ok());
    assert_eq!(result.unwrap().shape(), &[3, 2]);
}

#[test]
fn all_values_finite() {
    let data = make_high_dim(100, 10, 42);
    let embedding = Umap::new()
        .n_neighbors(10)
        .random_state(42)
        .fit_transform(data.view())
        .unwrap();
    assert!(
        embedding.iter().all(|v| v.is_finite()),
        "all embedding coordinates must be finite"
    );
}

#[test]
fn invalid_spread_and_non_finite_inputs_return_errors() {
    let data = array![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    assert!(matches!(
        Umap::new().n_neighbors(2).spread(0.0).fit(data.view()),
        Err(UmapError::InvalidSpread(_))
    ));
    assert!(matches!(
        Umap::new().n_neighbors(2).spread(-1.0).fit(data.view()),
        Err(UmapError::InvalidSpread(_))
    ));
    assert!(matches!(
        Umap::new()
            .n_neighbors(2)
            .min_dist(f64::NAN)
            .fit(data.view()),
        Err(UmapError::InvalidMinDist(_))
    ));

    let nan_data = array![[0.0, f64::NAN], [1.0, 1.0], [2.0, 2.0]];
    assert!(matches!(
        Umap::new().n_neighbors(2).fit(nan_data.view()),
        Err(UmapError::NonFiniteInput)
    ));

    let model = Umap::new().n_neighbors(2).random_state(42);
    let model = model.fit(data.view()).unwrap();
    let inf_query = array![[f64::INFINITY, 0.0]];
    assert!(matches!(
        model.transform(inf_query.view()),
        Err(UmapError::NonFiniteInput)
    ));
}

#[test]
fn all_identical_and_large_scale_inputs_remain_finite_and_separable() {
    let zeros = Array2::<f64>::zeros((10, 3));
    let emb_zeros = Umap::new()
        .n_neighbors(4)
        .random_state(42)
        .fit_transform(zeros.view())
        .unwrap();
    assert_eq!(emb_zeros.shape(), &[10, 2]);
    assert!(emb_zeros.iter().all(|v| v.is_finite()));

    // Scale by 1e5 to exercise dynamic sigma doubling (previously saturated at hi=1000.0)
    let centers = [[0.0, 0.0], [10.0, 10.0], [20.0, 0.0]];
    let (data, labels) = make_blobs(30, &centers, 0.5, 42);
    let large = &data * 1e5;
    let emb_large = Umap::new()
        .n_neighbors(10)
        .random_state(42)
        .fit_transform(large.view())
        .unwrap();
    assert!(emb_large.iter().all(|v| v.is_finite()));
    assert!(cluster_separation_ratio(emb_large.view(), &labels) > 1.5);
}

/// Finite rows whose distances overflow `f64` are an error, not a graph built
/// from infinite or NaN distances: Euclidean squares overflow beyond about
/// 1e154, and cosine's dot product and norms do too.
#[test]
fn overflowing_neighbour_distances_are_an_error() {
    let big = Array2::from_shape_fn((10, 2), |(i, j)| {
        (i as f64 + 1.0) * 1e200 * if j == 0 { 1.0 } else { -1.0 }
    });
    for metric in [DistanceMetric::Euclidean, DistanceMetric::Cosine] {
        assert!(
            matches!(
                Umap::new()
                    .n_neighbors(3)
                    .metric(metric)
                    .n_epochs(1)
                    .fit(big.view()),
                Err(UmapError::NumericalOverflow)
            ),
            "{metric:?}"
        );
    }
}

/// Codex's reproduction (raso-dp9): ordinary 50 x 3 data with a finite but
/// enormous learning rate. Each SGD step is a clipped gradient times the
/// learning rate, which overflows; the fit used to return Ok with every
/// coordinate non-finite.
fn extreme_rate() -> (Array2<f64>, Umap) {
    let x = Array2::from_shape_fn((50, 3), |(i, j)| ((i * 7 + j * 3) % 31) as f64);
    let umap = Umap::new()
        .n_neighbors(5)
        .init(UmapInit::Random)
        .random_state(0)
        .n_epochs(10)
        .spread(0.1)
        .min_dist(0.0)
        .learning_rate(f64::MAX);
    (x, umap)
}

#[test]
fn a_non_finite_embedding_is_an_error() {
    let (x, umap) = extreme_rate();
    assert_eq!(umap.fit(x.view()).err(), Some(UmapError::NumericalOverflow));
}

/// The same after an observer's stop: a model stopped early must not carry
/// non-finite coordinates either.
#[test]
fn a_non_finite_embedding_after_a_stop_is_an_error() {
    let (x, umap) = extreme_rate();
    let result = umap.fit_with(x.view(), |p: &raso::Progress| {
        if p.phase == raso::Phase::Optimization && p.step >= 2 {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    });
    assert_eq!(result.err(), Some(UmapError::NumericalOverflow));
}

#[test]
fn min_dist_above_spread_and_negative_learning_rate_are_rejected() {
    let data = Array2::from_shape_fn((20, 3), |(i, j)| (i * 3 + j) as f64 * 0.1);
    assert!(matches!(
        Umap::new()
            .n_neighbors(5)
            .min_dist(1.5)
            .spread(1.0)
            .fit(data.view()),
        Err(UmapError::MinDistAboveSpread { .. })
    ));
    assert!(
        Umap::new()
            .n_neighbors(5)
            .min_dist(1.0)
            .spread(1.0)
            .n_epochs(5)
            .fit(data.view())
            .is_ok()
    );
    for lr in [-0.5, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            Umap::new()
                .n_neighbors(5)
                .learning_rate(lr)
                .fit(data.view()),
            Err(UmapError::InvalidLearningRate(_))
        ));
    }
    assert!(
        Umap::new()
            .n_neighbors(5)
            .learning_rate(0.0)
            .n_epochs(5)
            .fit(data.view())
            .is_ok()
    );
}

/// Codex's PR #19 boundary case: points on a circle with n_neighbors 2 give a
/// cycle graph, whose first nontrivial Laplacian eigenvalue is double with the
/// first sine/cosine pair as eigenspace. With zero epochs the result is the
/// (rescaled) initialisation, so both columns must lie in that frequency on
/// both sides of the dense/sparse solver boundary (100 dense, 101 sparse).
#[test]
fn spectral_init_on_a_circle_uses_the_first_frequency_on_both_solver_paths() {
    for n in [100usize, 101] {
        let x = Array2::from_shape_fn((n, 2), |(i, j)| {
            let t = 2.0 * std::f64::consts::PI * i as f64 / n as f64;
            if j == 0 { t.cos() } else { t.sin() }
        });
        let model = Umap::new().n_neighbors(2).n_epochs(0).random_state(0);
        let emb = model.fit_transform(x.view()).unwrap();
        let model = model.fit(x.view()).unwrap();
        assert_eq!(model.init_used(), UmapInit::Spectral);
        let (c, s): (Vec<f64>, Vec<f64>) = (0..n)
            .map(|i| {
                let t = 2.0 * std::f64::consts::PI * i as f64 / n as f64;
                (t.cos(), t.sin())
            })
            .unzip();
        let unit = |v: &[f64]| {
            let norm = v.iter().map(|a| a * a).sum::<f64>().sqrt();
            v.iter().map(|a| a / norm).collect::<Vec<f64>>()
        };
        let (c, s) = (unit(&c), unit(&s));
        for col in 0..2 {
            let mean = emb.column(col).sum() / n as f64;
            let centred: Vec<f64> = emb.column(col).iter().map(|v| v - mean).collect();
            let energy: f64 = centred.iter().map(|v| v * v).sum();
            let dot = |b: &[f64]| centred.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
            let in_first = (dot(&c).powi(2) + dot(&s).powi(2)) / energy;
            assert!(in_first > 0.9999, "n={n}, column {col}: {in_first}");
        }
    }
}

#[test]
fn embedding_accessor_after_fit() {
    let data = make_high_dim(30, 5, 42);
    let model = Umap::new().n_neighbors(10).random_state(42);
    let model = model.fit(data.view()).unwrap();
    let emb = model.embedding();
    assert_eq!(emb.shape(), &[30, 2]);
}

#[test]
fn init_used_reports_the_requested_initialisation() {
    let x = Array2::from_shape_fn((60, 3), |(i, j)| {
        ((i * 7 + j * 3) % 11) as f64 + 0.1 * i as f64
    });
    let model = Umap::new().n_epochs(5).random_state(1);
    let model = model.fit(x.view()).unwrap();
    assert_eq!(model.init_used(), UmapInit::Spectral);
    let model = Umap::new()
        .n_epochs(5)
        .random_state(1)
        .init(UmapInit::Random);
    let model = model.fit(x.view()).unwrap();
    assert_eq!(model.init_used(), UmapInit::Random);
}
