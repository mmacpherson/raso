mod helpers;

use std::collections::HashSet;

use ndarray::{Array2, array};
use raso_hdbscan::{ClusterSelectionMethod, DistanceMetric, Hdbscan, HdbscanError};

use helpers::*;

// ---------------------------------------------------------------------------
// Parameter validation
// ---------------------------------------------------------------------------

#[test]
fn empty_input_returns_error() {
    let data = Array2::<f64>::zeros((0, 2));
    let result = Hdbscan::new().fit(data.view());
    assert!(matches!(result, Err(HdbscanError::EmptyInput)));
}

#[test]
fn min_cluster_size_below_two_returns_error() {
    let data = array![[0.0, 0.0], [1.0, 1.0]];
    let result = Hdbscan::new().min_cluster_size(1).fit(data.view());
    assert!(matches!(
        result,
        Err(HdbscanError::InvalidMinClusterSize(1))
    ));
}

#[test]
fn negative_epsilon_returns_error() {
    let data = array![[0.0, 0.0], [1.0, 1.0]];
    let result = Hdbscan::new()
        .cluster_selection_epsilon(-1.0)
        .fit(data.view());
    assert!(matches!(result, Err(HdbscanError::InvalidEpsilon(_))));
}

#[test]
fn single_point_is_noise() {
    let data = array![[42.0, 7.0]];
    let result = Hdbscan::new().min_cluster_size(2).fit(data.view()).unwrap();
    assert_eq!(result.labels, vec![-1]);
    assert_eq!(result.probabilities, vec![0.0]);
}

// ---------------------------------------------------------------------------
// Well-separated Gaussian blobs
// ---------------------------------------------------------------------------

#[test]
fn three_well_separated_blobs() {
    let (data, true_labels) = make_blobs(&[[0.0, 0.0], [10.0, 10.0], [20.0, 0.0]], 50, 0.5, 42);
    let result = Hdbscan::new().min_cluster_size(5).fit(data.view()).unwrap();

    assert_eq!(result.labels.len(), 150);
    let n_clusters = unique_clusters(&result.labels);
    assert_eq!(n_clusters, 3, "expected 3 clusters, got {n_clusters}");
    assert_label_agreement(&result.labels, &true_labels, 0.9);
}

#[test]
fn two_blobs_with_noise_points() {
    let (mut data, _) = make_blobs(&[[0.0, 0.0], [10.0, 10.0]], 50, 0.3, 7);
    // Add scattered noise points far from clusters
    let noise = array![
        [50.0, 50.0],
        [-40.0, 30.0],
        [25.0, -35.0],
        [-20.0, -20.0],
        [60.0, -10.0],
    ];
    data = ndarray::concatenate![ndarray::Axis(0), data, noise];

    let result = Hdbscan::new().min_cluster_size(5).fit(data.view()).unwrap();

    let n_clusters = unique_clusters(&result.labels);
    assert_eq!(n_clusters, 2, "expected 2 clusters, got {n_clusters}");

    let noise_labels: Vec<i32> = result.labels[100..].to_vec();
    assert!(
        noise_labels.iter().all(|&l| l == -1),
        "scattered points should be noise: {noise_labels:?}"
    );
}

#[test]
fn min_cluster_size_affects_cluster_count() {
    let (data, _) = make_blobs(&[[0.0, 0.0], [5.0, 5.0], [10.0, 0.0]], 10, 0.3, 99);

    let small = Hdbscan::new().min_cluster_size(3).fit(data.view()).unwrap();
    let large = Hdbscan::new()
        .min_cluster_size(15)
        .fit(data.view())
        .unwrap();

    let n_small = unique_clusters(&small.labels);
    let n_large = unique_clusters(&large.labels);
    assert!(
        n_small >= n_large,
        "smaller min_cluster_size should find >= clusters: {n_small} vs {n_large}"
    );
}

// ---------------------------------------------------------------------------
// Non-convex shapes (HDBSCAN's strength over k-means)
// ---------------------------------------------------------------------------

#[test]
fn moons_dataset() {
    let data = make_moons(100, 0.05, 42);
    let result = Hdbscan::new().min_cluster_size(5).fit(data.view()).unwrap();

    let n_clusters = unique_clusters(&result.labels);
    assert_eq!(
        n_clusters, 2,
        "moons should produce 2 clusters, got {n_clusters}"
    );
}

#[test]
fn concentric_circles() {
    let data = make_circles(100, 0.03, 0.3, 42);
    let result = Hdbscan::new().min_cluster_size(5).fit(data.view()).unwrap();

    let n_clusters = unique_clusters(&result.labels);
    assert_eq!(
        n_clusters, 2,
        "circles should produce 2 clusters, got {n_clusters}"
    );
}

// ---------------------------------------------------------------------------
// Varying density (HDBSCAN's key advantage over DBSCAN)
// ---------------------------------------------------------------------------

#[test]
fn varying_density_blobs() {
    let data = make_varying_density_blobs(
        &[[0.0, 0.0], [15.0, 15.0], [30.0, 0.0]],
        &[0.3, 1.5, 0.5],
        50,
        42,
    );
    let result = Hdbscan::new().min_cluster_size(5).fit(data.view()).unwrap();

    let n_clusters = unique_clusters(&result.labels);
    assert!(
        n_clusters >= 2,
        "varying density should find >= 2 clusters, got {n_clusters}"
    );
}

// ---------------------------------------------------------------------------
// Cluster selection methods
// ---------------------------------------------------------------------------

#[test]
fn eom_vs_leaf_cluster_counts() {
    let (data, _) = make_blobs(
        &[[0.0, 0.0], [3.0, 3.0], [3.5, 3.5], [10.0, 0.0]],
        30,
        0.3,
        42,
    );

    let eom = Hdbscan::new()
        .min_cluster_size(5)
        .cluster_selection_method(ClusterSelectionMethod::Eom)
        .fit(data.view())
        .unwrap();
    let leaf = Hdbscan::new()
        .min_cluster_size(5)
        .cluster_selection_method(ClusterSelectionMethod::Leaf)
        .fit(data.view())
        .unwrap();

    let n_eom = unique_clusters(&eom.labels);
    let n_leaf = unique_clusters(&leaf.labels);
    assert!(
        n_leaf >= n_eom,
        "leaf should find >= clusters than EOM: leaf={n_leaf}, eom={n_eom}"
    );
}

// ---------------------------------------------------------------------------
// Cluster selection epsilon
// ---------------------------------------------------------------------------

#[test]
fn epsilon_merges_nearby_clusters() {
    let (data, _) = make_blobs(&[[0.0, 0.0], [1.5, 1.5], [10.0, 10.0]], 30, 0.3, 42);

    let tight = Hdbscan::new()
        .min_cluster_size(5)
        .cluster_selection_epsilon(0.0)
        .fit(data.view())
        .unwrap();
    let loose = Hdbscan::new()
        .min_cluster_size(5)
        .cluster_selection_epsilon(5.0)
        .fit(data.view())
        .unwrap();

    let n_tight = unique_clusters(&tight.labels);
    let n_loose = unique_clusters(&loose.labels);
    assert!(
        n_loose <= n_tight,
        "larger epsilon should merge clusters: tight={n_tight}, loose={n_loose}"
    );
}

// ---------------------------------------------------------------------------
// Distance metrics
// ---------------------------------------------------------------------------

#[test]
fn euclidean_and_manhattan_agree_on_easy_case() {
    let (data, _) = make_blobs(&[[0.0, 0.0], [20.0, 20.0]], 30, 0.5, 42);

    let euc = Hdbscan::new()
        .min_cluster_size(5)
        .metric(DistanceMetric::Euclidean)
        .fit(data.view())
        .unwrap();
    let man = Hdbscan::new()
        .min_cluster_size(5)
        .metric(DistanceMetric::Manhattan)
        .fit(data.view())
        .unwrap();

    assert_eq!(unique_clusters(&euc.labels), 2);
    assert_eq!(unique_clusters(&man.labels), 2);
    assert_label_agreement(&euc.labels, &man.labels, 0.95);
}

// ---------------------------------------------------------------------------
// Membership probabilities
// ---------------------------------------------------------------------------

#[test]
fn probabilities_are_valid() {
    let (data, _) = make_blobs(&[[0.0, 0.0], [10.0, 10.0]], 50, 0.5, 42);
    let result = Hdbscan::new().min_cluster_size(5).fit(data.view()).unwrap();

    for (i, &p) in result.probabilities.iter().enumerate() {
        assert!(
            (0.0..=1.0).contains(&p),
            "probability[{i}] = {p} out of [0, 1]"
        );
        if result.labels[i] == -1 {
            assert_eq!(p, 0.0, "noise point {i} should have probability 0.0");
        }
    }
}

#[test]
fn cluster_centers_have_high_probability() {
    let centers = [[0.0, 0.0], [20.0, 20.0]];
    let (data, _) = make_blobs(&centers, 50, 0.3, 42);
    let result = Hdbscan::new().min_cluster_size(5).fit(data.view()).unwrap();

    // First point in each cluster (near center) should have high membership
    assert!(
        result.probabilities[0] > 0.5,
        "center-region point should have high probability"
    );
    assert!(
        result.probabilities[50] > 0.5,
        "center-region point should have high probability"
    );
}

// ---------------------------------------------------------------------------
// Cluster persistence / stability
// ---------------------------------------------------------------------------

#[test]
fn persistence_matches_cluster_count() {
    let (data, _) = make_blobs(&[[0.0, 0.0], [10.0, 10.0], [20.0, 0.0]], 50, 0.5, 42);
    let result = Hdbscan::new().min_cluster_size(5).fit(data.view()).unwrap();

    let n_clusters = unique_clusters(&result.labels);
    assert_eq!(
        result.cluster_persistence.len(),
        n_clusters,
        "persistence vec should have one entry per cluster"
    );
    for (i, &p) in result.cluster_persistence.iter().enumerate() {
        assert!(p >= 0.0, "persistence[{i}] = {p} should be non-negative");
    }
}

// ---------------------------------------------------------------------------
// allow_single_cluster
// ---------------------------------------------------------------------------

#[test]
fn allow_single_cluster_flag() {
    let (data, _) = make_blobs(&[[0.0, 0.0]], 100, 0.5, 42);

    let no_single = Hdbscan::new()
        .min_cluster_size(5)
        .allow_single_cluster(false)
        .fit(data.view())
        .unwrap();
    let yes_single = Hdbscan::new()
        .min_cluster_size(5)
        .allow_single_cluster(true)
        .fit(data.view())
        .unwrap();

    // Without allow_single_cluster, a single blob may be all noise
    let n_no = unique_clusters(&no_single.labels);
    let n_yes = unique_clusters(&yes_single.labels);
    assert!(
        n_yes >= n_no,
        "allow_single_cluster should permit finding 1 cluster: no={n_no}, yes={n_yes}"
    );
}

// ---------------------------------------------------------------------------
// Determinism
// ---------------------------------------------------------------------------

#[test]
fn deterministic_results() {
    let (data, _) = make_blobs(&[[0.0, 0.0], [10.0, 10.0]], 50, 0.5, 42);
    let r1 = Hdbscan::new().min_cluster_size(5).fit(data.view()).unwrap();
    let r2 = Hdbscan::new().min_cluster_size(5).fit(data.view()).unwrap();
    assert_eq!(
        r1.labels, r2.labels,
        "same input should produce identical labels"
    );
}

// ---------------------------------------------------------------------------
// Higher-dimensional data
// ---------------------------------------------------------------------------

#[test]
fn higher_dimensional_blobs() {
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rand_distr::{Distribution, Normal};

    let mut rng = StdRng::seed_from_u64(42);
    let normal = Normal::new(0.0, 0.5).unwrap();
    let n_per = 40;
    let dims = 10;
    let mut data = Array2::zeros((n_per * 2, dims));

    for i in 0..n_per {
        for d in 0..dims {
            data[[i, d]] = normal.sample(&mut rng);
            data[[n_per + i, d]] = 10.0 + normal.sample(&mut rng);
        }
    }

    let result = Hdbscan::new().min_cluster_size(5).fit(data.view()).unwrap();
    let n_clusters = unique_clusters(&result.labels);
    assert_eq!(
        n_clusters, 2,
        "10D blobs should produce 2 clusters, got {n_clusters}"
    );
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn unique_clusters(labels: &[i32]) -> usize {
    labels
        .iter()
        .filter(|&&l| l >= 0)
        .collect::<HashSet<_>>()
        .len()
}

/// Check that two label vectors agree up to permutation on at least `min_frac`
/// of points (ignoring noise labels).
fn assert_label_agreement(predicted: &[i32], expected: &[i32], min_frac: f64) {
    assert_eq!(predicted.len(), expected.len());

    // Build mapping from predicted → expected cluster ids
    use std::collections::HashMap;
    let mut mapping: HashMap<i32, HashMap<i32, usize>> = HashMap::new();
    for (&p, &e) in predicted.iter().zip(expected.iter()) {
        if p >= 0 && e >= 0 {
            *mapping.entry(p).or_default().entry(e).or_default() += 1;
        }
    }

    // For each predicted cluster, find best matching expected cluster
    let mut best_map: HashMap<i32, i32> = HashMap::new();
    for (&pred_id, counts) in &mapping {
        let best = counts.iter().max_by_key(|&(_, &c)| c).unwrap();
        best_map.insert(pred_id, *best.0);
    }

    let agree: usize = predicted
        .iter()
        .zip(expected.iter())
        .filter(|&(&p, &e)| p >= 0 && e >= 0 && best_map.get(&p) == Some(&e))
        .count();
    let total: usize = expected.iter().filter(|&&e| e >= 0).count();
    let frac = agree as f64 / total as f64;

    assert!(
        frac >= min_frac,
        "label agreement {frac:.2} < required {min_frac:.2}"
    );
}
