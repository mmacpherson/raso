//! Reference tests for KMeans: golden fixtures from scikit-learn, R kmeans and
//! Clustering.jl on data with a reliably reachable optimum, plus cases ported
//! from scikit-learn (BSD-3-Clause) and Clustering.jl (MIT). See
//! docs/tests-kmeans.md and THIRD_PARTY_NOTICES.

mod reference_support;

use ndarray::{Array2, array};
use raso::cluster::KMeans;
use reference_support::*;

fn golden(input: &str, reference: &str) {
    let (input, reference) = (load(input), load(reference));
    let x = matrix(&input["data"]);
    let k = count(&input, "n_clusters");
    // Several seeds: the optimum must not depend on a lucky start.
    for seed in [0, 1, 42] {
        let mut model = KMeans::new()
            .n_clusters(k)
            .n_init(50)
            .tol(0.0)
            .max_iter(1000)
            .random_state(seed);
        let labels = wide(model.fit_predict(x.view()).expect("fit"));
        let theirs = integers(&reference["labels"]);
        assert_eq!(partition(&labels), partition(&theirs), "seed {seed}");
        let centers = model.cluster_centers().unwrap();
        let expected = matrix(&reference["centers"]);
        let scale = x.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        for (&ours, &other) in labels.iter().zip(&theirs) {
            for (&a, &e) in centers
                .row(ours as usize)
                .iter()
                .zip(expected.row(other as usize))
            {
                close("center", a, e, TOL * scale);
            }
        }
        let inertia = real(&reference, "inertia");
        close(
            "inertia",
            model.inertia().unwrap(),
            inertia,
            TOL * inertia.max(1.0),
        );
    }
}

macro_rules! golden {
    ($name:ident $(, $r:tt)?) => {
        mod $name {
            use super::*;
            const INPUT: &str = include_str!(concat!("fixtures/kmeans/", stringify!($name), ".json"));
            #[test]
            fn matches_sklearn() {
                golden(INPUT, INPUT);
            }
            #[test]
            fn matches_clustering_jl() {
                golden(INPUT, include_str!(concat!("fixtures/kmeans/", stringify!($name), ".jl.json")));
            }
            $(
                #[test]
                fn $r() {
                    golden(INPUT, include_str!(concat!("fixtures/kmeans/", stringify!($name), ".r.json")));
                }
            )?
        }
    };
}

golden!(separated, matches_r);
golden!(five_dimensional, matches_r);
golden!(overlapping, matches_r);
golden!(single_cluster, matches_r);
golden!(duplicates, matches_r);
golden!(one_per_point);

// ---------------------------------------------------------------- ported cases
// scikit-learn: https://github.com/scikit-learn/scikit-learn/blob/1.9.1/sklearn/cluster/tests/test_k_means.py
// Clustering.jl: https://github.com/JuliaStats/Clustering.jl/blob/v0.15.8/test/kmeans.jl

fn distances(a: &Array2<f64>, b: &Array2<f64>) -> Array2<f64> {
    Array2::from_shape_fn((a.nrows(), b.nrows()), |(i, j)| {
        let d = &a.row(i) - &b.row(j);
        d.dot(&d).sqrt()
    })
}

fn blobs(per: usize, centers: usize, dim: usize) -> Array2<f64> {
    let noise = normal(per * centers, dim, 91);
    let places = normal(centers, dim, 92) * 8.0;
    Array2::from_shape_fn((per * centers, dim), |(i, j)| {
        places[[i % centers, j]] + noise[[i, j]]
    })
}

/// `test_kmeans_predict` (scikit-learn).
#[test]
fn sklearn_predict_reproduces_training_labels_and_centers() {
    let x = blobs(20, 10, 10);
    let mut model = KMeans::new().n_clusters(10);
    let labels = model.fit_predict(x.view()).unwrap();
    assert_eq!(model.predict(x.view()).unwrap(), labels);
    let centers = model.cluster_centers().unwrap().clone();
    assert_eq!(
        model.predict(centers.view()).unwrap().to_vec(),
        (0..10).collect::<Vec<i32>>()
    );
}

/// `test_transform` and `test_fit_transform` (scikit-learn).
#[test]
fn sklearn_transform_is_distance_to_centers() {
    let x = blobs(20, 3, 2);
    let mut model = KMeans::new().n_clusters(3);
    model.fit(x.view()).unwrap();
    let centers = model.cluster_centers().unwrap().clone();
    for points in [&centers, &x] {
        let actual = model.transform(points.view()).unwrap();
        for (&a, &e) in actual.iter().zip(&distances(points, &centers)) {
            close("distance", a, e, 1e-7 * e);
        }
    }
    assert!(
        model
            .transform(centers.view())
            .unwrap()
            .diag()
            .iter()
            .all(|&v| v == 0.0)
    );
}

/// `test_n_init` (scikit-learn): more restarts never give a worse objective.
/// raso has no random initialisation, so k-means++ is used.
#[test]
fn sklearn_more_restarts_do_not_increase_inertia() {
    let x = blobs(20, 6, 2);
    let mut previous = f64::INFINITY;
    for n_init in [1, 5, 10] {
        let mut model = KMeans::new().n_clusters(6).n_init(n_init).max_iter(1);
        model.fit(x.view()).unwrap();
        assert!(model.inertia().unwrap() <= previous);
        previous = model.inertia().unwrap();
    }
}

/// `test_kmeans_warns_less_centers_than_unique_points` (scikit-learn): only the
/// distinct points can hold clusters. raso has no warning channel.
#[test]
fn sklearn_duplicates_leave_only_distinct_clusters() {
    let x = array![[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 0.0]];
    let labels = wide(KMeans::new().n_clusters(4).fit_predict(x.view()).unwrap());
    assert_eq!(partition(&labels).len(), 3);
}

/// `"k=1 and k=n corner cases"` (Clustering.jl, MIT), unweighted. Julia's
/// columns are points, so the matrix is transposed here.
#[test]
fn clustering_jl_one_cluster_and_one_per_point() {
    let x = array![[0.5, 1.0, 3.0], [1.0, 0.5, 2.0], [2.0, 0.0, 1.0]];
    let mut one = KMeans::new().n_clusters(1);
    assert_eq!(one.fit_predict(x.view()).unwrap(), array![0, 0, 0]);
    for (&a, &e) in one
        .cluster_centers()
        .unwrap()
        .iter()
        .zip(&[7.0 / 6.0, 0.5, 2.0])
    {
        close("center", a, e, 1e-15);
    }
    let mut each = KMeans::new().n_clusters(3);
    let labels = each.fit_predict(x.view()).unwrap();
    assert_eq!(partition(&wide(labels.iter().copied())).len(), 3);
    for (i, &l) in labels.iter().enumerate() {
        assert_eq!(each.cluster_centers().unwrap().row(l as usize), x.row(i));
    }
}

// ------------------------------------------------- traces from fixed starts

/// Lloyd's algorithm from given centres, stopped after 1, 2 and 3 iterations
/// and run to convergence: scikit-learn (`.json`), Clustering.jl `kmeans!`
/// (`.jl.json`) and R `kmeans(algorithm = "Lloyd")` (`.r.json`, only run).
/// R reports the assignment its centres were computed from, the others (and
/// raso) the assignment to the returned centres, so R's labels and inertia are
/// compared only at convergence.
fn trace(input: &str, julia: &str, r: &str) {
    let (input, julia, r) = (load(input), load(julia), load(r));
    let (x, start) = (matrix(&input["data"]), matrix(&input["init"]));
    let scale = x.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let runs = input["runs"].as_array().expect("runs");
    for (i, run) in runs.iter().enumerate() {
        let max_iter = count(run, "max_iter");
        let mut model = KMeans::new()
            .n_clusters(start.nrows())
            .init_centers(start.clone())
            .tol(0.0)
            .max_iter(max_iter);
        let labels = wide(model.fit_predict(x.view()).expect("fit"));
        let last = i + 1 == runs.len();
        for (name, reference) in [
            ("sklearn", run),
            ("Clustering.jl", &julia["runs"][i]),
            ("R", &r["runs"][i]),
        ] {
            let label = format!("{name}, max_iter {max_iter}");
            assert_eq!(count(reference, "max_iter"), max_iter);
            for (&a, &e) in model
                .cluster_centers()
                .unwrap()
                .iter()
                .zip(&matrix(&reference["centers"]))
            {
                close(&label, a, e, TOL * scale);
            }
            if name != "R" || last {
                assert_eq!(labels, integers(&reference["labels"]), "{label}");
                let inertia = real(reference, "inertia");
                close(&label, model.inertia().unwrap(), inertia, TOL * inertia);
            }
        }
        assert_eq!(
            model.n_iter(),
            Some(count(run, "n_iter")),
            "max_iter {max_iter}"
        );
    }
}

macro_rules! trace {
    ($name:ident, $file:literal) => {
        #[test]
        fn $name() {
            trace(
                include_str!(concat!("fixtures/kmeans/trace_", $file, ".json")),
                include_str!(concat!("fixtures/kmeans/trace_", $file, ".jl.json")),
                include_str!(concat!("fixtures/kmeans/trace_", $file, ".r.json")),
            );
        }
    };
}

trace!(trace_overlapping, "overlapping");
trace!(trace_five_dimensional, "five_dimensional");
trace!(trace_separated_with_two_starts_in_one_group, "separated");

// ------------------------------------- ported cases that start from centres
// https://github.com/scikit-learn/scikit-learn/blob/1.9.1/sklearn/cluster/tests/test_k_means.py
// (BSD-3-Clause), Lloyd only.

fn from_centers(x: &Array2<f64>, start: Array2<f64>) -> KMeans {
    let mut model = KMeans::new().n_clusters(start.nrows()).init_centers(start);
    model.fit(x.view()).expect("fit");
    model
}

fn all_close(label: &str, actual: &Array2<f64>, expected: &Array2<f64>) {
    assert_eq!(actual.dim(), expected.dim(), "{label}");
    for (&a, &e) in actual.iter().zip(expected) {
        close(label, a, e, 1e-7 * e.abs().max(1e-12));
    }
}

/// `test_kmeans_results`. Upstream's sample weights `[3, 1, 1, 3]` are written
/// here as repeated rows.
#[test]
fn sklearn_results_computed_by_hand() {
    let rows = array![[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [1.0, 1.0]];
    let x = rows.select(ndarray::Axis(0), &[0, 0, 0, 1, 2, 3, 3, 3]);
    let model = from_centers(&x, array![[0.0, 0.0], [1.0, 1.0]]);
    assert_eq!(
        wide(model.labels().unwrap().to_vec()),
        [0, 0, 0, 0, 1, 1, 1, 1]
    );
    close("inertia", model.inertia().unwrap(), 0.375, 1e-7 * 0.375);
    all_close(
        "centers",
        model.cluster_centers().unwrap(),
        &array![[0.125, 0.0], [0.875, 1.0]],
    );
    assert_eq!(model.n_iter(), Some(2));
}

/// `test_kmeans_relocated_clusters`: either way of breaking the tie is accepted.
#[test]
fn sklearn_empty_clusters_are_relocated() {
    let x = array![[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [1.0, 1.0]];
    let model = from_centers(&x, array![[0.5, 0.5], [3.0, 3.0]]);
    close("inertia", model.inertia().unwrap(), 0.25, 1e-7 * 0.25);
    assert_eq!(model.n_iter(), Some(3));
    let labels = wide(model.labels().unwrap().to_vec());
    let centers = model.cluster_centers().unwrap();
    if labels == [0, 0, 1, 1] {
        all_close("centers", centers, &array![[0.25, 0.0], [0.75, 1.0]]);
    } else {
        assert_eq!(labels, [1, 1, 0, 0]);
        all_close("centers", centers, &array![[0.75, 1.0], [0.25, 0.0]]);
    }
}

/// `test_kmeans_empty_cluster_relocated`, upstream's weights `[1.9, 0.1]` as
/// nineteen rows and one.
#[test]
fn sklearn_heavy_point_keeps_both_clusters() {
    let x = Array2::from_shape_fn((20, 1), |(i, _)| if i < 19 { -1.0 } else { 1.0 });
    let model = from_centers(&x, array![[-1.0], [10.0]]);
    assert_eq!(partition(&wide(model.labels().unwrap().to_vec())).len(), 2);
    all_close(
        "centers",
        model.cluster_centers().unwrap(),
        &array![[-1.0], [1.0]],
    );
}

/// `test_k_means_1_iteration`: assign, average, assign again.
#[test]
fn sklearn_one_iteration_is_assign_average_assign() {
    let x = normal(100, 5, 33);
    let start = x.slice(ndarray::s![..5, ..]).to_owned();
    let nearest = |centers: &Array2<f64>| -> Vec<i64> {
        x.rows()
            .into_iter()
            .map(|row| {
                (0..5)
                    .min_by(|&a, &b| {
                        let d = |c: usize| (&row - &centers.row(c)).mapv(|v| v * v).sum();
                        d(a).total_cmp(&d(b))
                    })
                    .unwrap() as i64
            })
            .collect()
    };
    let first = nearest(&start);
    let mut centers = Array2::zeros((5, 5));
    for c in 0..5 {
        let members: Vec<usize> = (0..100).filter(|&i| first[i] == c as i64).collect();
        let mean = x
            .select(ndarray::Axis(0), &members)
            .mean_axis(ndarray::Axis(0));
        centers
            .row_mut(c)
            .assign(&mean.expect("every start is a row"));
    }
    let mut model = KMeans::new().n_clusters(5).init_centers(start).max_iter(1);
    model.fit(x.view()).expect("fit");
    all_close("centers", model.cluster_centers().unwrap(), &centers);
    assert_eq!(wide(model.labels().unwrap().to_vec()), nearest(&centers));
}

/// `test_relocating_with_duplicates` (upstream also expects a warning).
#[test]
fn sklearn_relocating_with_duplicates_stops_after_one_iteration() {
    let x = array![[0.0, 0.0], [1.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 1.0]];
    let model = from_centers(&x, x.clone());
    assert_eq!(model.n_iter(), Some(1));
}
