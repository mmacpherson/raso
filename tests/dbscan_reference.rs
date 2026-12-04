//! Reference tests for DBSCAN: golden fixtures from scikit-learn, R dbscan and
//! Clustering.jl, plus cases ported from scikit-learn (BSD-3-Clause) and
//! Clustering.jl (MIT). See docs/tests-density-hierarchy.md and
//! THIRD_PARTY_NOTICES.

mod reference_support;

use ndarray::{Array2, array};
use raso::cluster::ClusterError;
use raso::cluster::{Dbscan, DistanceMetric};
use reference_support::*;
use serde_json::Value;

fn metric(name: &str) -> DistanceMetric {
    match name {
        "euclidean" => DistanceMetric::Euclidean,
        "manhattan" => DistanceMetric::Manhattan,
        "cosine" => DistanceMetric::Cosine,
        other => panic!("unknown metric {other}"),
    }
}

/// Labels and core sample indices.
fn run(
    x: &Array2<f64>,
    metric: DistanceMetric,
    eps: f64,
    min_samples: usize,
) -> (Vec<i64>, Vec<i64>) {
    let model = Dbscan::new()
        .metric(metric)
        .eps(eps)
        .min_samples(min_samples);
    let labels = wide(model.fit_predict(x.view()).expect("fit"));
    let model = model.fit(x.view()).expect("fit");
    let core = model
        .core_sample_indices()
        .iter()
        .map(|&i| i as i64)
        .collect();
    (labels, core)
}

fn runs<'a>(
    input: &Value,
    fixture: &'a Value,
) -> impl Iterator<Item = (Vec<i64>, Vec<i64>, &'a Value, String)> {
    let x = matrix(&input["data"]);
    fixture["runs"]
        .as_array()
        .expect("runs")
        .iter()
        .map(move |r| {
            let name = text(r, "metric");
            let (eps, m) = (real(r, "eps"), count(r, "min_samples"));
            let (labels, core) = run(&x, metric(name), eps, m);
            (labels, core, r, format!("{name} eps={eps} min_samples={m}"))
        })
}

/// scikit-learn: identical labels, including numbering and shared borders.
fn exact(input: &str, reference: &str) {
    let (input, reference) = (load(input), load(reference));
    for (labels, core, expected, id) in runs(&input, &reference) {
        assert_eq!(core, integers(&expected["core"]), "{id}: core samples");
        assert_eq!(labels, integers(&expected["labels"]), "{id}: labels");
    }
}

/// Clustering.jl: core samples and the partition they induce. Its border and
/// noise assignment is not compared here; see `clustering_jl_borders`.
fn cores(input: &str, reference: &str) {
    let (input, reference) = (load(input), load(reference));
    for (labels, core, expected, id) in runs(&input, &reference) {
        assert_eq!(core, integers(&expected["core"]), "{id}: core samples");
        let restrict = |all: &[i64]| -> Vec<i64> {
            let mut kept = vec![-1; all.len()];
            for &i in &core {
                kept[i as usize] = all[i as usize];
            }
            kept
        };
        assert_eq!(
            partition(&restrict(&labels)),
            partition(&restrict(&integers(&expected["labels"]))),
            "{id}: core partition"
        );
    }
}

macro_rules! golden {
    ($name:ident, $file:literal) => {
        mod $name {
            use super::*;
            const SK: &str = include_str!(concat!("fixtures/dbscan/", $file, ".json"));
            #[test]
            fn matches_sklearn() {
                exact(SK, SK);
            }
            #[test]
            fn matches_r_dbscan() {
                exact(
                    SK,
                    include_str!(concat!("fixtures/dbscan/", $file, ".r.json")),
                );
            }
            #[test]
            fn core_clusters_match_clustering_jl() {
                cores(
                    SK,
                    include_str!(concat!("fixtures/dbscan/", $file, ".jl.json")),
                );
            }
        }
    };
}

golden!(blobs, "blobs");
golden!(moons, "moons");
golden!(tied_grid, "tied_grid");
golden!(shared_border, "shared_border");
golden!(shared_border_reversed, "shared_border_reversed");
golden!(duplicates, "duplicates");

#[test]
fn cosine_matches_sklearn() {
    let sk = include_str!("fixtures/dbscan/cosine.json");
    exact(sk, sk);
}

/// Reference fault: Clustering.jl 0.15.8 marks the neighbours of every explored
/// point, core or not, as members
/// (<https://github.com/JuliaStats/Clustering.jl/blob/v0.15.8/src/dbscan.jl>), so
/// it clusters points with no core sample within `eps`. raso, scikit-learn and R
/// call those noise. Every disagreement is one of those; a border point within
/// reach of two clusters, which the two assign differently; or a border point
/// that Clustering.jl moves to a cluster with no core sample within reach.
#[test]
fn clustering_jl_differs_only_on_border_and_unreachable_points() {
    let (mut unreachable, mut shared, mut stolen) = (0, 0, 0);
    for (input, reference) in [
        (
            include_str!("fixtures/dbscan/blobs.json"),
            include_str!("fixtures/dbscan/blobs.jl.json"),
        ),
        (
            include_str!("fixtures/dbscan/moons.json"),
            include_str!("fixtures/dbscan/moons.jl.json"),
        ),
        (
            include_str!("fixtures/dbscan/tied_grid.json"),
            include_str!("fixtures/dbscan/tied_grid.jl.json"),
        ),
        (
            include_str!("fixtures/dbscan/duplicates.json"),
            include_str!("fixtures/dbscan/duplicates.jl.json"),
        ),
        (
            include_str!("fixtures/dbscan/shared_border.json"),
            include_str!("fixtures/dbscan/shared_border.jl.json"),
        ),
        (
            include_str!("fixtures/dbscan/shared_border_reversed.json"),
            include_str!("fixtures/dbscan/shared_border_reversed.jl.json"),
        ),
    ] {
        let (input, reference) = (load(input), load(reference));
        let x = matrix(&input["data"]);
        for (labels, core, expected, id) in runs(&input, &reference) {
            let theirs = integers(&expected["labels"]);
            let (eps, kind) = (real(expected, "eps"), metric(text(expected, "metric")));
            // Our cluster label of each of their clusters, read off core points.
            let ours_of = |their: i64| {
                core.iter()
                    .find(|&&c| theirs[c as usize] == their)
                    .map(|&c| labels[c as usize])
            };
            for i in 0..labels.len() {
                let mapped = if theirs[i] < 0 {
                    Some(-1)
                } else {
                    ours_of(theirs[i])
                };
                if mapped == Some(labels[i]) {
                    continue;
                }
                assert!(!core.contains(&(i as i64)), "{id}: core point {i} differs");
                let near: std::collections::BTreeSet<i64> = core
                    .iter()
                    .filter(|&&c| {
                        let d = &x.row(i) - &x.row(c as usize);
                        let distance = match kind {
                            DistanceMetric::Manhattan => d.mapv(f64::abs).sum(),
                            _ => d.dot(&d).sqrt(),
                        };
                        distance <= eps
                    })
                    .map(|&c| labels[c as usize])
                    .collect();
                if labels[i] < 0 {
                    assert!(near.is_empty() && theirs[i] >= 0, "{id}: point {i}");
                    unreachable += 1;
                    continue;
                }
                // Both cluster the point, in different clusters.
                let claimed = mapped.unwrap_or_else(|| panic!("{id}: point {i} unmatched"));
                assert!(near.contains(&labels[i]) && claimed >= 0, "{id}: point {i}");
                if near.contains(&claimed) {
                    shared += 1;
                } else {
                    stolen += 1;
                }
            }
        }
    }
    assert!(
        unreachable > 0 && shared > 0 && stolen > 0,
        "{unreachable} unreachable, {shared} shared, {stolen} claimed from out of reach"
    );
}

/// Intended: DBSCAN's `min_samples` counts the point itself (as scikit-learn and
/// R do), and zero vectors have the shared cosine convention.
#[test]
fn cosine_zero_vectors_cluster_together() {
    let x = array![[0.0, 0.0], [0.0, 0.0], [1.0, 2.0]];
    let (labels, core) = run(&x, DistanceMetric::Cosine, 0.5, 2);
    assert_eq!(labels, [0, 0, -1]);
    assert_eq!(core, [0, 1]);
}

// ---------------------------------------------------------------- ported cases
// scikit-learn: https://github.com/scikit-learn/scikit-learn/blob/1.9.1/sklearn/cluster/tests/test_dbscan.py
// Clustering.jl: https://github.com/JuliaStats/Clustering.jl/blob/v0.15.8/test/dbscan.jl

fn clusters(labels: &[i64]) -> usize {
    partition(labels).len()
}

/// Ported from `test_dbscan_feature` (scikit-learn, BSD-3-Clause), on
/// upstream's `generate_clustered_data` input.
#[test]
fn sklearn_feature_input_gives_three_clusters() {
    let x = matrix(&load(include_str!("fixtures/dbscan/sklearn_clustered_input.json"))["data"]);
    let (labels, _) = run(&x, DistanceMetric::Euclidean, 0.8, 10);
    assert_eq!(clusters(&labels), 3);
}

/// Ported from `test_dbscan_no_core_samples` (scikit-learn, BSD-3-Clause), on
/// upstream's input with its default radius.
#[test]
fn sklearn_sparse_like_data_has_no_core_samples() {
    let x = matrix(&load(include_str!("fixtures/dbscan/sklearn_no_core_input.json"))["data"]);
    let (labels, core) = run(&x, DistanceMetric::Euclidean, 0.5, 6);
    assert!(core.is_empty());
    assert!(labels.iter().all(|&l| l == -1));
}

/// Ported from `test_boundaries` (scikit-learn, BSD-3-Clause).
#[test]
fn sklearn_radius_and_min_samples_are_inclusive() {
    let e = DistanceMetric::Euclidean;
    assert!(run(&array![[0.0], [1.0]], e, 2.0, 2).1.contains(&0));
    let x = array![[0.0], [1.0], [1.0]];
    assert!(run(&x, e, 1.0, 2).1.contains(&0));
    assert!(!run(&x, e, 0.99, 2).1.contains(&0));
}

/// Ported from `test_dbscan_core_samples_toy` (scikit-learn, BSD-3-Clause).
#[test]
fn sklearn_core_samples_toy() {
    let x = array![[0.0], [2.0], [3.0], [4.0], [6.0], [8.0], [10.0]];
    let cases: [(usize, &[i64], &[i64]); 4] = [
        (1, &[0, 1, 2, 3, 4, 5, 6], &[0, 1, 1, 1, 2, 3, 4]),
        (2, &[1, 2, 3], &[-1, 0, 0, 0, -1, -1, -1]),
        (3, &[2], &[-1, 0, 0, 0, -1, -1, -1]),
        (4, &[], &[-1; 7]),
    ];
    for (min_samples, core, labels) in cases {
        let (l, c) = run(&x, DistanceMetric::Euclidean, 1.0, min_samples);
        assert_eq!(c, core, "min_samples={min_samples}");
        assert_eq!(l, labels, "min_samples={min_samples}");
    }
}

/// Ported from `"Simple 2D tests"` (Clustering.jl, MIT), `min_neighbors = 1`.
#[test]
fn clustering_jl_simple_2d() {
    let x = array![[10.0, 0.0], [0.0, 10.0], [10.5, 0.1]];
    let n = |rows: usize, eps: f64| {
        let part = x.slice(ndarray::s![..rows, ..]).to_owned();
        clusters(&run(&part, DistanceMetric::Euclidean, eps, 1).0)
    };
    assert_eq!([n(3, 20.0), n(3, 1.0), n(3, 0.1)], [1, 2, 3]);
    assert_eq!([n(2, 20.0), n(2, 1.0)], [1, 2]);
    assert_eq!([n(1, 20.0), n(1, 1.0)], [1, 1]);
}

/// From the `n=0 samples` case of the same test set, where Clustering.jl returns
/// zero clusters. raso intentionally rejects an empty matrix; there is no
/// conversion, callers handle the empty case.
#[test]
fn empty_input_is_rejected() {
    let x = Array2::<f64>::zeros((0, 2));
    let outcome = Dbscan::new()
        .eps(20.0)
        .min_samples(1)
        .fit(x.view())
        .map(|_| ());
    assert!(
        matches!(outcome, Err(ClusterError::InvalidInput(_))),
        "{outcome:?}"
    );
}

/// Ported from `"detecting outliers (#190)"` (Clustering.jl, MIT). raso has no
/// `min_cluster_size`, so clusters under three points are discarded here.
#[test]
fn clustering_jl_detects_outliers() {
    let values = [
        0.828, 0.134, 0.821, 0.630, 0.784, 0.674, 0.436, 0.089, 0.777, 0.526, 0.200, 0.908, 0.929,
        0.835, 0.553, 0.647, 0.672, 0.234, 0.536, 0.617,
    ];
    let x = Array2::from_shape_fn((values.len(), 1), |(i, _)| values[i]);
    let found = |eps: f64| {
        let (labels, core) = run(&x, DistanceMetric::Euclidean, eps, 1);
        assert_eq!(core.len(), values.len());
        let mut groups: Vec<Vec<usize>> = partition(&labels).into_iter().collect();
        groups.retain(|g| g.len() >= 3);
        groups
    };
    // Upstream's one-based indices, converted.
    let zero = |ids: &[usize]| ids.iter().map(|i| i - 1).collect::<Vec<_>>();
    let first = zero(&[1, 3, 5, 9, 12, 13, 14]);
    let second = zero(&[2, 8, 11, 18]);
    let third = zero(&[4, 6, 10, 15, 16, 17, 19, 20]);
    assert_eq!(
        found(0.075),
        vec![first.clone(), second.clone(), third.clone()]
    );
    let mut grown = third;
    grown.push(6);
    grown.sort_unstable();
    assert_eq!(found(0.1), vec![first, second, grown]);
}
