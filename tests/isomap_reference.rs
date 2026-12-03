//! Reference tests for Isomap: golden fixtures from scikit-learn and
//! ManifoldLearning.jl, plus cases ported from scikit-learn (BSD-3-Clause).
//! See docs/tests-manifold.md and THIRD_PARTY_NOTICES.

mod reference_support;

use ndarray::{Array2, s};
use raso::projection::Isomap;
use reference_support::*;

fn fitted(x: &Array2<f64>, neighbors: usize, k: usize) -> (Isomap, Array2<f64>) {
    let mut model = Isomap::new().n_neighbors(neighbors).n_components(k);
    let scores = model.fit_transform(x.view()).expect("fit");
    (model, scores)
}

fn golden(input: &str, reference: &str) {
    let (input, reference) = (load(input), load(reference));
    let k = count(&input, "n_components");
    let (model, scores) = fitted(&matrix(&input["train"]), count(&input, "n_neighbors"), k);
    if !reference["geodesics"].is_null() {
        let expected = matrix(&reference["geodesics"]);
        for (&a, &e) in model.geodesic_distances().unwrap().iter().zip(&expected) {
            close("geodesic", a, e, TOL * e);
        }
    }
    let values = model.eigenvalues().unwrap().to_vec();
    relative(
        "eigenvalue",
        &values[..k],
        &numbers(&reference["eigenvalues"]),
        TOL,
    );
    columns_up_to_sign(
        "train score",
        &scores,
        &matrix(&reference["train_scores"]),
        TOL,
        None,
    );
    if !reference["test_scores"].is_null() {
        // Each held-out column may flip with its training column, so compare
        // them joined.
        let join = |a: &Array2<f64>, b: &Array2<f64>| {
            ndarray::concatenate(ndarray::Axis(0), &[a.view(), b.view()]).unwrap()
        };
        let test = model
            .transform(matrix(&input["test"]).view())
            .expect("transform");
        columns_up_to_sign(
            "held-out score",
            &join(&scores, &test),
            &join(
                &matrix(&reference["train_scores"]),
                &matrix(&reference["test_scores"]),
            ),
            TOL,
            None,
        );
    }
}

macro_rules! golden {
    ($name:ident) => {
        mod $name {
            use super::*;
            const INPUT: &str =
                include_str!(concat!("fixtures/isomap/", stringify!($name), ".json"));
            #[test]
            fn matches_sklearn() {
                golden(INPUT, INPUT);
            }
            #[test]
            fn matches_manifoldlearning() {
                golden(
                    INPUT,
                    include_str!(concat!("fixtures/isomap/", stringify!($name), ".jl.json")),
                );
            }
        }
    };
}

golden!(swiss_roll);
golden!(s_curve);
golden!(gaussian);
golden!(complete_graph);

// ---------------------------------------------------------------- ported cases
// https://github.com/scikit-learn/scikit-learn/blob/1.9.1/sklearn/manifold/tests/test_isomap.py
// (BSD-3-Clause)

fn pairwise(x: &Array2<f64>) -> Array2<f64> {
    Array2::from_shape_fn((x.nrows(), x.nrows()), |(i, j)| {
        let d = &x.row(i) - &x.row(j);
        d.dot(&d).sqrt()
    })
}

/// `test_isomap_simple_grid`: with all neighbours, distances are preserved.
#[test]
fn sklearn_grid_distances_are_preserved() {
    let grid = Array2::from_shape_fn((25, 2), |(i, j)| {
        if j == 0 {
            (i / 5) as f64
        } else {
            (i % 5) as f64
        }
    });
    let (_, scores) = fitted(&grid, 24, 2);
    for (&a, &e) in pairwise(&scores).iter().zip(&pairwise(&grid)) {
        close("distance", a, e, 1e-7 * e);
    }
}

/// `test_transform`, on upstream's S-curve and noisy copy. Two neighbours leave
/// the graph disconnected.
#[test]
#[ignore = "divergence: raso rejects a disconnected neighbour graph; scikit-learn warns and joins components"]
fn sklearn_noisy_points_re_embed_nearby() {
    let input = load(include_str!("fixtures/isomap/sklearn_s_curve_input.json"));
    let (model, scores) = fitted(&matrix(&input["data"]), 2, 10);
    let again = model
        .transform(matrix(&input["noisy"]).view())
        .expect("transform");
    let rms = (&scores - &again).mapv(|v| v * v).mean().unwrap().sqrt();
    assert!(rms < 2.0 * 0.01, "rms {rms}");
}

/// `test_multiple_connected_components`.
#[test]
#[ignore = "divergence: raso rejects a disconnected neighbour graph; scikit-learn warns and joins components"]
fn sklearn_disconnected_graph_is_completed() {
    let x = ndarray::array![[0.0], [1.0], [2.0], [5.0], [6.0], [7.0]];
    let mut model = Isomap::new().n_neighbors(2);
    assert!(model.fit(x.slice(s![.., ..])).is_ok());
}
