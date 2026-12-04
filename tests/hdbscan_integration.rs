mod hdbscan_helpers;

use std::collections::HashSet;

use ndarray::{Array2, array};
use raso::cluster::hdbscan::{ClusterSelectionMethod, DistanceMetric, Hdbscan, HdbscanError};

use hdbscan_helpers::*;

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
    assert_eq!(result.labels().as_slice().unwrap(), vec![-1]);
    assert_eq!(result.probabilities().as_slice().unwrap(), vec![0.0]);
}

// ---------------------------------------------------------------------------
// Well-separated Gaussian blobs
// ---------------------------------------------------------------------------

#[test]
fn three_well_separated_blobs() {
    let (data, true_labels) = make_blobs(&[[0.0, 0.0], [10.0, 10.0], [20.0, 0.0]], 50, 0.5, 42);
    let result = Hdbscan::new().min_cluster_size(5).fit(data.view()).unwrap();

    assert_eq!(result.labels().as_slice().unwrap().len(), 150);
    let n_clusters = unique_clusters(result.labels().as_slice().unwrap());
    assert_eq!(n_clusters, 3, "expected 3 clusters, got {n_clusters}");
    assert_label_agreement(result.labels().as_slice().unwrap(), &true_labels, 0.9);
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

    let n_clusters = unique_clusters(result.labels().as_slice().unwrap());
    assert_eq!(n_clusters, 2, "expected 2 clusters, got {n_clusters}");

    let noise_labels: Vec<i32> = result.labels().as_slice().unwrap()[100..].to_vec();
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

    let n_small = unique_clusters(small.labels().as_slice().unwrap());
    let n_large = unique_clusters(large.labels().as_slice().unwrap());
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

    let n_clusters = unique_clusters(result.labels().as_slice().unwrap());
    assert_eq!(
        n_clusters, 2,
        "moons should produce 2 clusters, got {n_clusters}"
    );
}

#[test]
fn concentric_circles() {
    let data = make_circles(100, 0.03, 0.3, 42);
    let result = Hdbscan::new().min_cluster_size(5).fit(data.view()).unwrap();

    let n_clusters = unique_clusters(result.labels().as_slice().unwrap());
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

    let n_clusters = unique_clusters(result.labels().as_slice().unwrap());
    assert_eq!(
        n_clusters, 3,
        "varying density should find all 3 clusters, got {n_clusters}"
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

    let n_eom = unique_clusters(eom.labels().as_slice().unwrap());
    let n_leaf = unique_clusters(leaf.labels().as_slice().unwrap());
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

    let n_tight = unique_clusters(tight.labels().as_slice().unwrap());
    let n_loose = unique_clusters(loose.labels().as_slice().unwrap());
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

    assert_eq!(unique_clusters(euc.labels().as_slice().unwrap()), 2);
    assert_eq!(unique_clusters(man.labels().as_slice().unwrap()), 2);
    assert_label_agreement(
        euc.labels().as_slice().unwrap(),
        man.labels().as_slice().unwrap(),
        0.95,
    );
}

// ---------------------------------------------------------------------------
// Membership probabilities
// ---------------------------------------------------------------------------

#[test]
fn probabilities_are_valid() {
    let (data, _) = make_blobs(&[[0.0, 0.0], [10.0, 10.0]], 50, 0.5, 42);
    let result = Hdbscan::new().min_cluster_size(5).fit(data.view()).unwrap();

    for (i, &p) in result
        .probabilities()
        .as_slice()
        .unwrap()
        .iter()
        .enumerate()
    {
        assert!(
            (0.0..=1.0).contains(&p),
            "probability[{i}] = {p} out of [0, 1]"
        );
        if result.labels().as_slice().unwrap()[i] == -1 {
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
        result.probabilities().as_slice().unwrap()[0] > 0.5,
        "center-region point should have high probability"
    );
    assert!(
        result.probabilities().as_slice().unwrap()[50] > 0.5,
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

    let n_clusters = unique_clusters(result.labels().as_slice().unwrap());
    assert_eq!(
        result.cluster_persistence().as_slice().unwrap().len(),
        n_clusters,
        "persistence vec should have one entry per cluster"
    );
    for (i, &p) in result
        .cluster_persistence()
        .as_slice()
        .unwrap()
        .iter()
        .enumerate()
    {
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

    // With allow_single_cluster=false, a single blob cannot be returned as 1
    // cluster (it yields either noise or sub-clusters); with true, it yields 1.
    let n_no = unique_clusters(no_single.labels().as_slice().unwrap());
    let n_yes = unique_clusters(yes_single.labels().as_slice().unwrap());
    assert_ne!(
        n_no, 1,
        "allow_single_cluster=false should not return a single cluster"
    );
    assert_eq!(
        n_yes, 1,
        "allow_single_cluster=true should find 1 cluster on a single blob, got {n_yes}"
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
        r1.labels().as_slice().unwrap(),
        r2.labels().as_slice().unwrap(),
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
    let n_clusters = unique_clusters(result.labels().as_slice().unwrap());
    assert_eq!(
        n_clusters, 2,
        "10D blobs should produce 2 clusters, got {n_clusters}"
    );
}

// ---------------------------------------------------------------------------
// Regressions: root handling, duplicates, and normalized persistence
// ---------------------------------------------------------------------------

#[test]
fn eom_does_not_drop_clusters_when_root_disallowed() {
    let data = array![[0.0], [1.0], [2.1], [3.1]];
    let result = Hdbscan::new()
        .min_cluster_size(2)
        .min_samples(1)
        .allow_single_cluster(false)
        .cluster_selection_method(ClusterSelectionMethod::Eom)
        .fit(data.view())
        .unwrap();

    assert_eq!(unique_clusters(result.labels().as_slice().unwrap()), 2);
    assert_eq!(
        result.labels().as_slice().unwrap()[0],
        result.labels().as_slice().unwrap()[1]
    );
    assert_eq!(
        result.labels().as_slice().unwrap()[2],
        result.labels().as_slice().unwrap()[3]
    );
    assert_ne!(
        result.labels().as_slice().unwrap()[0],
        result.labels().as_slice().unwrap()[2]
    );
}

#[test]
fn epsilon_merge_respects_allow_single_cluster_false() {
    let data = array![[0.0], [0.1], [10.0], [10.1]];

    for method in [ClusterSelectionMethod::Eom, ClusterSelectionMethod::Leaf] {
        let disallowed = Hdbscan::new()
            .min_cluster_size(2)
            .min_samples(1)
            .cluster_selection_epsilon(100.0)
            .allow_single_cluster(false)
            .cluster_selection_method(method)
            .fit(data.view())
            .unwrap();
        assert_eq!(
            unique_clusters(disallowed.labels().as_slice().unwrap()),
            2,
            "method {method:?} should keep 2 clusters when allow_single_cluster=false"
        );

        let allowed = Hdbscan::new()
            .min_cluster_size(2)
            .min_samples(1)
            .cluster_selection_epsilon(100.0)
            .allow_single_cluster(true)
            .cluster_selection_method(method)
            .fit(data.view())
            .unwrap();
        assert_eq!(
            unique_clusters(allowed.labels().as_slice().unwrap()),
            1,
            "method {method:?} should merge to 1 cluster when allow_single_cluster=true"
        );
    }
}

#[test]
fn duplicate_points_have_finite_unit_probabilities_and_persistence() {
    let data = array![[0.0], [0.0], [10.0], [10.0]];
    let result = Hdbscan::new()
        .min_cluster_size(2)
        .min_samples(1)
        .fit(data.view())
        .unwrap();

    assert_eq!(unique_clusters(result.labels().as_slice().unwrap()), 2);
    for (i, &p) in result
        .probabilities()
        .as_slice()
        .unwrap()
        .iter()
        .enumerate()
    {
        assert!(p.is_finite(), "probability[{i}] is not finite: {p}");
        assert!(
            (p - 1.0).abs() < 1e-12,
            "duplicate core point {i} should have probability 1.0, got {p}"
        );
    }
    for (i, &pers) in result
        .cluster_persistence()
        .as_slice()
        .unwrap()
        .iter()
        .enumerate()
    {
        assert!(pers.is_finite(), "persistence[{i}] is not finite: {pers}");
        assert!(
            (0.0..=1.0).contains(&pers),
            "persistence[{i}] out of [0, 1]: {pers}"
        );
    }

    // Mixed duplicate / non-duplicate clusters: upstream convention reports
    // persistence 1.0 for every selected cluster when global max lambda is inf.
    let mixed = array![[0.0], [0.0], [10.0], [10.1]];
    let mixed_res = Hdbscan::new()
        .min_cluster_size(2)
        .min_samples(1)
        .fit(mixed.view())
        .unwrap();
    assert_eq!(unique_clusters(mixed_res.labels().as_slice().unwrap()), 2);
    assert_eq!(
        mixed_res.cluster_persistence().as_slice().unwrap(),
        vec![1.0, 1.0]
    );
    assert!(
        mixed_res
            .probabilities()
            .as_slice()
            .unwrap()
            .iter()
            .all(|&p| (p - 1.0).abs() < 1e-12)
    );
}

#[test]
fn cluster_persistence_and_probabilities_match_reference() {
    // Unequal-density pairs: global_max_lambda = 10.0, birth = 1/9.9
    let unequal = array![[0.0], [0.1], [10.0], [10.2]];
    let res = Hdbscan::new()
        .min_cluster_size(2)
        .min_samples(1)
        .fit(unequal.view())
        .unwrap();
    assert_eq!(res.cluster_persistence().as_slice().unwrap().len(), 2);
    let mut pers = res.cluster_persistence().as_slice().unwrap().to_vec();
    pers.sort_by(|a, b| a.partial_cmp(b).unwrap());
    assert!((pers[0] - 0.489899).abs() < 1e-5, "got {pers:?}");
    assert!((pers[1] - 0.989899).abs() < 1e-5, "got {pers:?}");

    // 6-point fixture checking both persistence and membership probabilities
    let six = array![[0.0], [0.1], [0.4], [10.0], [10.2], [10.6]];
    let res6 = Hdbscan::new()
        .min_cluster_size(2)
        .min_samples(1)
        .fit(six.view())
        .unwrap();
    assert_eq!(res6.cluster_persistence().as_slice().unwrap().len(), 2);
    let mut pers6 = res6.cluster_persistence().as_slice().unwrap().to_vec();
    pers6.sort_by(|a, b| a.partial_cmp(b).unwrap());
    assert!((pers6[0] - 0.40625).abs() < 1e-5, "got {pers6:?}");
    assert!((pers6[1] - 0.767361).abs() < 1e-5, "got {pers6:?}");

    // Reference probabilities: [1.0, 1.0, 1/3, 1.0, 1.0, 1/2]
    assert!((res6.probabilities().as_slice().unwrap()[0] - 1.0).abs() < 1e-6);
    assert!((res6.probabilities().as_slice().unwrap()[1] - 1.0).abs() < 1e-6);
    assert!(
        (res6.probabilities().as_slice().unwrap()[2] - (1.0 / 3.0)).abs() < 1e-6,
        "got {}",
        res6.probabilities().as_slice().unwrap()[2]
    );
    assert!((res6.probabilities().as_slice().unwrap()[3] - 1.0).abs() < 1e-6);
    assert!((res6.probabilities().as_slice().unwrap()[4] - 1.0).abs() < 1e-6);
    assert!(
        (res6.probabilities().as_slice().unwrap()[5] - 0.5).abs() < 1e-6,
        "got {}",
        res6.probabilities().as_slice().unwrap()[5]
    );
}

#[test]
fn many_identical_points_do_not_produce_nan_stability() {
    // >= 2 * min_cluster_size identical points previously triggered INF - INF = NaN
    // in stability computation when both birth and fallout occurred at distance 0.
    let all_same = array![[0.0], [0.0], [0.0], [0.0], [0.0], [0.0]];
    let res = Hdbscan::new()
        .min_cluster_size(2)
        .min_samples(1)
        .allow_single_cluster(true)
        .fit(all_same.view())
        .unwrap();
    assert!(
        res.probabilities()
            .as_slice()
            .unwrap()
            .iter()
            .all(|p| p.is_finite())
    );
    assert!(
        res.cluster_persistence()
            .as_slice()
            .unwrap()
            .iter()
            .all(|p| p.is_finite())
    );

    let two_quads = array![[0.0], [0.0], [0.0], [0.0], [10.0], [10.0], [10.0], [10.0],];
    let res2 = Hdbscan::new()
        .min_cluster_size(2)
        .min_samples(1)
        .fit(two_quads.view())
        .unwrap();
    assert_eq!(unique_clusters(res2.labels().as_slice().unwrap()), 2);
    assert!(
        res2.probabilities()
            .as_slice()
            .unwrap()
            .iter()
            .all(|&p| p.is_finite() && (0.0..=1.0).contains(&p))
    );
    assert!(
        res2.cluster_persistence()
            .as_slice()
            .unwrap()
            .iter()
            .all(|&p| p.is_finite() && (0.0..=1.0).contains(&p))
    );
}

#[test]
fn non_finite_inputs_and_invalid_min_samples_return_errors() {
    let data = array![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    assert!(matches!(
        Hdbscan::new().min_samples(0).fit(data.view()),
        Err(HdbscanError::InvalidMinSamples(0))
    ));
    assert!(matches!(
        Hdbscan::new()
            .cluster_selection_epsilon(f64::NAN)
            .fit(data.view()),
        Err(HdbscanError::InvalidEpsilon(_))
    ));
    let nan_data = array![[0.0, f64::NAN], [1.0, 1.0], [2.0, 2.0]];
    assert!(matches!(
        Hdbscan::new().fit(nan_data.view()),
        Err(HdbscanError::NonFiniteInput)
    ));
}

#[test]
fn cosine_metric_clusters_angular_groups() {
    let data = array![
        [1.0, 0.0],
        [10.0, 0.2],
        [5.0, -0.1],
        [0.0, 1.0],
        [0.2, 10.0],
        [-0.1, 5.0],
        [-1.0, 0.0],
        [-10.0, 0.2],
        [-5.0, -0.1],
    ];
    let res = Hdbscan::new()
        .min_cluster_size(2)
        .min_samples(1)
        .metric(DistanceMetric::Cosine)
        .fit(data.view())
        .unwrap();
    assert_eq!(unique_clusters(res.labels().as_slice().unwrap()), 3);
    assert_eq!(
        res.labels().as_slice().unwrap()[0],
        res.labels().as_slice().unwrap()[1]
    );
    assert_eq!(
        res.labels().as_slice().unwrap()[1],
        res.labels().as_slice().unwrap()[2]
    );
    assert_eq!(
        res.labels().as_slice().unwrap()[3],
        res.labels().as_slice().unwrap()[4]
    );
    assert_eq!(
        res.labels().as_slice().unwrap()[6],
        res.labels().as_slice().unwrap()[7]
    );
    assert_ne!(
        res.labels().as_slice().unwrap()[0],
        res.labels().as_slice().unwrap()[3]
    );
    assert_ne!(
        res.labels().as_slice().unwrap()[3],
        res.labels().as_slice().unwrap()[6]
    );
}

#[test]
fn eom_vs_leaf_differential_four_level_tree() {
    // 4-level tree where EOM merges {4,5,6,7} into its parent while Leaf keeps 5 clusters.
    let data = array![
        [0.0],
        [0.1],
        [1.0],
        [1.1],
        [5.0],
        [5.8],
        [6.7],
        [7.5],
        [20.0],
        [20.5]
    ];
    let eom = Hdbscan::new()
        .min_cluster_size(2)
        .min_samples(1)
        .cluster_selection_method(ClusterSelectionMethod::Eom)
        .fit(data.view())
        .unwrap();
    let leaf = Hdbscan::new()
        .min_cluster_size(2)
        .min_samples(1)
        .cluster_selection_method(ClusterSelectionMethod::Leaf)
        .fit(data.view())
        .unwrap();

    assert_eq!(unique_clusters(eom.labels().as_slice().unwrap()), 4);
    assert_eq!(unique_clusters(leaf.labels().as_slice().unwrap()), 5);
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

/// When the root is the only selected cluster, points that leave it before its
/// death lambda (or before lambda = 1/epsilon) are noise, as in upstream
/// `do_labelling`. Expected labels generated with python hdbscan 0.8.44:
/// `uv run --with hdbscan==0.8.44 --with numpy python`, data =
/// `np.round(np.random.RandomState(0).rand(24, 2), 2)`,
/// `HDBSCAN(min_cluster_size=4, min_samples=3, allow_single_cluster=True,
/// cluster_selection_epsilon=eps).fit(data).labels_` for eps in {0.0, 0.25}.
#[test]
fn allow_single_cluster_root_labels_match_upstream() {
    let data = ndarray::array![
        [0.55, 0.72],
        [0.6, 0.54],
        [0.42, 0.65],
        [0.44, 0.89],
        [0.96, 0.38],
        [0.79, 0.53],
        [0.57, 0.93],
        [0.07, 0.09],
        [0.02, 0.83],
        [0.78, 0.87],
        [0.98, 0.8],
        [0.46, 0.78],
        [0.12, 0.64],
        [0.14, 0.94],
        [0.52, 0.41],
        [0.26, 0.77],
        [0.46, 0.57],
        [0.02, 0.62],
        [0.61, 0.62],
        [0.94, 0.68],
        [0.36, 0.44],
        [0.7, 0.06],
        [0.67, 0.67],
        [0.21, 0.13],
    ];
    let expected: [(f64, [i32; 24]); 2] = [
        (
            0.0,
            [
                0, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1, 0, -1, -1, -1, -1, -1, -1, 0, -1, -1, -1,
                0, -1,
            ],
        ),
        (
            0.25,
            [
                0, 0, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0, 0, -1, 0, 0, 0, -1, 0, -1,
            ],
        ),
    ];
    for (eps, labels) in expected {
        let result = Hdbscan::new()
            .min_cluster_size(4)
            .min_samples(3)
            .allow_single_cluster(true)
            .cluster_selection_epsilon(eps)
            .fit(data.view())
            .unwrap();
        assert_eq!(
            result.labels().as_slice().unwrap(),
            labels.to_vec(),
            "epsilon = {eps}"
        );
        for (label, p) in result
            .labels()
            .as_slice()
            .unwrap()
            .iter()
            .zip(result.probabilities().as_slice().unwrap())
        {
            assert_eq!(*label == -1, *p == 0.0, "noise iff zero probability");
        }
    }
}

/// An exact EOM stability tie keeps the parent, as in the HDBSCAN* definition
/// and hdbscan 0.8.44 (which labels case "a" of the selection audit as one
/// cluster). A near-tie that only float32 rounding makes exact is decided in
/// f64: hdbscan sums in float32 and keeps the root on case "a'", where raso's
/// children are more stable by about 3e-9 and are selected.
#[test]
fn eom_exact_tie_keeps_the_parent_and_near_tie_is_decided_in_f64() {
    let fit = |xs: &[f64]| {
        let data = Array2::from_shape_fn((xs.len(), 2), |(i, j)| if j == 0 { xs[i] } else { 0.0 });
        Hdbscan::new()
            .min_cluster_size(2)
            .min_samples(1)
            .cluster_selection_method(ClusterSelectionMethod::Eom)
            .allow_single_cluster(true)
            .fit(data.view())
            .unwrap()
    };
    assert_eq!(
        fit(&[0.0, 1.0, 2.0, 4.0, 5.0]).labels().as_slice().unwrap(),
        vec![0; 5]
    );
    let s = 1.0 - 1e-9;
    let near = fit(&[0.0, 1.0, 2.0, 4.0, 4.0 + s, 4.0 + 2.0 * s]);
    assert_eq!(unique_clusters(near.labels().as_slice().unwrap()), 2);
}

/// An explicit min_samples must be below n_samples; the default derived from
/// min_cluster_size is clamped instead, so tiny data still fits.
#[test]
fn explicit_min_samples_above_the_data_is_rejected_and_the_default_is_clamped() {
    let data = Array2::from_shape_fn((4, 2), |(i, j)| (i * 3 + j) as f64);
    assert!(
        Hdbscan::new()
            .min_cluster_size(2)
            .min_samples(3)
            .fit(data.view())
            .is_ok()
    );
    assert_eq!(
        Hdbscan::new()
            .min_cluster_size(2)
            .min_samples(4)
            .fit(data.view())
            .unwrap_err(),
        HdbscanError::MinSamplesTooLarge {
            min_samples: 4,
            n_samples: 4
        }
    );
    // Unset min_samples defaults to min_cluster_size (here 4 = n_samples).
    assert!(Hdbscan::new().min_cluster_size(4).fit(data.view()).is_ok());
    // Fewer points than min_cluster_size: all noise, no error about min_samples.
    let result = Hdbscan::new()
        .min_cluster_size(10)
        .fit(data.view())
        .unwrap();
    assert!(result.labels().as_slice().unwrap().iter().all(|&l| l == -1));
}

#[test]
fn fit_predict_returns_the_labels_of_fit() {
    let (data, _) = make_blobs(&[[0.0, 0.0], [10.0, 10.0], [0.0, 10.0]], 30, 0.8, 11);
    let params = Hdbscan::new().min_cluster_size(5);
    let labels = params.fit_predict(data.view()).unwrap();
    let model = params.fit(data.view()).unwrap();
    assert_eq!(&labels, model.labels());
    assert_eq!(labels, model.into_labels());
    assert!(matches!(
        Hdbscan::new().fit_predict(Array2::<f64>::zeros((0, 2)).view()),
        Err(HdbscanError::EmptyInput)
    ));
}
