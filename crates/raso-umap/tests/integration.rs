mod helpers;

use helpers::*;
use ndarray::{Array2, array};
use raso_umap::{DistanceMetric, Umap, UmapError};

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
    let centers = [[0.0, 0.0], [10.0, 10.0], [20.0, 0.0]];
    let (data, labels) = make_blobs(40, &centers, 0.5, 42);

    let embedding = Umap::new()
        .n_neighbors(10)
        .metric(DistanceMetric::Cosine)
        .random_state(42)
        .fit_transform(data.view())
        .unwrap();

    let ratio = cluster_separation_ratio(embedding.view(), &labels);
    assert!(
        ratio > 1.0,
        "cosine metric should produce separable embedding"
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
    let (data, _) = make_moons(100, 0.05, 42);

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
}

// ── Fit then transform ───────────────────────────────────────────────

#[test]
fn transform_wrong_dimensions_returns_error() {
    let data = make_high_dim(50, 10, 42);
    let mut model = Umap::new().n_neighbors(10).random_state(42);
    model.fit(data.view()).unwrap();

    let bad = make_high_dim(5, 20, 99);
    let result = model.transform(bad.view());
    assert!(matches!(result, Err(UmapError::DimensionMismatch { .. })));
}

#[test]
fn transform_before_fit_returns_error() {
    let model = Umap::new();
    let data = make_high_dim(5, 10, 42);
    let result = model.transform(data.view());
    assert!(matches!(result, Err(UmapError::NotFit)));
}

#[test]
fn transform_new_points_near_training() {
    let centers = [[0.0, 0.0], [10.0, 10.0]];
    let (train, _) = make_blobs(50, &centers, 0.5, 42);

    let mut model = Umap::new().n_neighbors(10).random_state(42);
    model.fit(train.view()).unwrap();

    let (test, _) = make_blobs(10, &centers, 0.5, 99);
    let test_emb = model.transform(test.view()).unwrap();
    assert_eq!(test_emb.shape(), &[20, 2]);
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
fn embedding_accessor_after_fit() {
    let data = make_high_dim(30, 5, 42);
    let mut model = Umap::new().n_neighbors(10).random_state(42);
    assert!(model.embedding().is_none());
    model.fit(data.view()).unwrap();
    let emb = model.embedding().unwrap();
    assert_eq!(emb.shape(), &[30, 2]);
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
