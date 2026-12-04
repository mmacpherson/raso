//! Reference tests for truncated SVD: golden fixtures from scikit-learn and R
//! svd, plus cases ported from scikit-learn (BSD-3-Clause). See
//! docs/tests-svd-kernel.md and THIRD_PARTY_NOTICES.

mod reference_support;

use ndarray::{Array1, Array2, Axis, array};
use raso::projection::{TruncatedSvd, TruncatedSvdModel};
use reference_support::*;
use serde_json::Value;

fn fit(input: &Value) -> (TruncatedSvdModel, Array2<f64>, Array2<f64>) {
    let model = TruncatedSvd::new().n_components(count(input, "n_components"));
    let train = model
        .fit_transform(matrix(&input["train"]).view())
        .expect("fit");
    let model = model.fit(matrix(&input["train"]).view()).expect("fit");
    let test = model
        .transform(matrix(&input["test"]).view())
        .expect("transform");
    (model, train, test)
}

fn golden(input: &str, reference: &str) {
    let (input, reference) = (load(input), load(reference));
    let (model, train, test) = fit(&input);
    let slice = |v: &Array1<f64>| v.to_vec();
    for (name, actual) in [
        ("singular_values", slice(model.singular_values())),
        ("explained_variance", slice(model.explained_variance())),
        (
            "explained_variance_ratio",
            slice(model.explained_variance_ratio()),
        ),
    ] {
        relative(name, &actual, &numbers(&reference[name]), TOL);
    }
    let transpose = |m: &Array2<f64>| m.t().to_owned();
    columns_up_to_sign(
        "component",
        &transpose(model.components()),
        &transpose(&matrix(&reference["components"])),
        TOL,
        // Components are unit vectors.
        Some(1.0),
    );
    columns_up_to_sign(
        "train score",
        &train,
        &matrix(&reference["train_scores"]),
        TOL,
        None,
    );
    columns_up_to_sign(
        "test score",
        &test,
        &matrix(&reference["test_scores"]),
        TOL,
        None,
    );
}

/// raso's largest-magnitude-positive rule is also scikit-learn's.
fn signs(input: &str) {
    let input = load(input);
    let (model, ..) = fit(&input);
    for (a, e) in model
        .components()
        .rows()
        .into_iter()
        .zip(matrix(&input["components"]).rows())
    {
        assert!(
            a.dot(&e) > 0.0,
            "a component has the opposite sign to scikit-learn"
        );
    }
}

macro_rules! golden {
    ($name:ident) => {
        mod $name {
            use super::*;
            const INPUT: &str = include_str!(concat!(
                "fixtures/truncated_svd/",
                stringify!($name),
                ".json"
            ));
            #[test]
            fn matches_sklearn() {
                golden(INPUT, INPUT);
            }
            #[test]
            fn matches_r_svd() {
                golden(
                    INPUT,
                    include_str!(concat!(
                        "fixtures/truncated_svd/",
                        stringify!($name),
                        ".r.json"
                    )),
                );
            }
            #[test]
            fn component_signs_match_sklearn() {
                signs(INPUT);
            }
        }
    };
}

golden!(tall);
golden!(wide);
golden!(offset);
golden!(counts);

// ---------------------------------------------------------------- ported cases
// https://github.com/scikit-learn/scikit-learn/blob/1.9.1/sklearn/decomposition/tests/test_truncated_svd.py
// (BSD-3-Clause). Sparse containers become dense arrays.

/// Upstream's `X_sparse` fixture.
fn tfidf_like() -> Array2<f64> {
    let v = load(include_str!(
        "fixtures/truncated_svd/sklearn_sparse_input.json"
    ));
    let shape = integers(&v["shape"]);
    let mut x = Array2::zeros((shape[0] as usize, shape[1] as usize));
    for ((r, c), value) in integers(&v["rows"])
        .into_iter()
        .zip(integers(&v["cols"]))
        .zip(numbers(&v["values"]))
    {
        x[[r as usize, c as usize]] = value;
    }
    x
}

fn fitted(x: &Array2<f64>, k: usize) -> TruncatedSvdModel {
    TruncatedSvd::new()
        .n_components(k)
        .fit(x.view())
        .expect("fit")
}

#[test]
fn sklearn_attributes_have_the_requested_shape() {
    let x = tfidf_like();
    for k in [10, 25, 41, 55] {
        assert_eq!(fitted(&x, k).components().dim(), (k, x.ncols()));
    }
}

#[test]
fn sklearn_too_many_components_are_rejected() {
    // raso allows k = min(n, d), as scikit-learn's randomized solver does.
    assert!(
        TruncatedSvd::new()
            .n_components(56)
            .fit(tfidf_like().view())
            .is_err()
    );
}

#[test]
fn sklearn_inverse_transform_is_close_with_many_components() {
    let x = tfidf_like();
    let model = TruncatedSvd::new().n_components(52);
    let scores = model.fit_transform(x.view()).unwrap();
    let model = model.fit(x.view()).unwrap();
    let rebuilt = model.inverse_transform(scores.view()).unwrap();
    // Upstream's bound. It is loose by design, not because of the solver: three
    // of the 55 components are dropped, so the error is not zero.
    for (&a, &e) in rebuilt.iter().zip(&x) {
        close("reconstruction", a, e, 2e-1 + 1e-1 * e.abs());
    }
    // Added: the exact identities behind it. The residual energy is that of the
    // dropped singular values, and with all 55 components nothing is lost.
    let full = TruncatedSvd::new().n_components(55);
    let all_scores = full.fit_transform(x.view()).unwrap();
    let full = full.fit(x.view()).unwrap();
    let dropped: f64 = full.singular_values().iter().skip(52).map(|s| s * s).sum();
    let residual: f64 = (&rebuilt - &x).iter().map(|v| v * v).sum();
    close("residual energy", residual, dropped, 1e-11 * dropped);
    for (&a, &e) in full
        .inverse_transform(all_scores.view())
        .unwrap()
        .iter()
        .zip(&x)
    {
        close("full reconstruction", a, e, 1e-12);
    }
}

#[test]
fn sklearn_explained_variance_is_score_variance() {
    let x = tfidf_like();
    for k in [10, 20] {
        let model = TruncatedSvd::new().n_components(k);
        let scores = model.fit_transform(x.view()).unwrap();
        let model = model.fit(x.view()).unwrap();
        let ratio = model.explained_variance_ratio();
        assert!(ratio.iter().all(|&r| r > 0.0));
        assert!(ratio.sum() < 1.0);
        let expected = scores.var_axis(Axis(0), 0.0) / x.var_axis(Axis(0), 0.0).sum();
        relative("ratio", &ratio.to_vec(), &expected.to_vec(), 1e-7);
    }
}

#[test]
fn sklearn_ten_and_twenty_components_agree() {
    let x = tfidf_like();
    let ten = fitted(&x, 10).explained_variance_ratio().clone();
    let twenty = fitted(&x, 20).explained_variance_ratio().clone();
    // Upstream allows for its randomized solver; an exact one gives the same
    // leading ratios whatever k is.
    relative("leading", &ten.to_vec(), &twenty.to_vec()[..10], 1e-12);
    assert!(twenty.sum() > ten.sum());
}

#[test]
fn sklearn_singular_values_are_score_norms() {
    let x = normal(100, 80, 51);
    let model = TruncatedSvd::new().n_components(2);
    let scores = model.fit_transform(x.view()).unwrap();
    let model = model.fit(x.view()).unwrap();
    let values = model.singular_values();
    let frobenius: f64 = scores.iter().map(|v| v * v).sum();
    // Exact identities for an exact solver, so far tighter than upstream's
    // tolerances for its randomized one.
    close(
        "frobenius",
        values.dot(values),
        frobenius,
        1e-12 * frobenius,
    );
    let norms: Vec<f64> = scores
        .columns()
        .into_iter()
        .map(|c| c.dot(&c).sqrt())
        .collect();
    relative("norms", &values.to_vec(), &norms, 1e-12);
}

/// From `test_singular_values_expected`, where upstream asks 1e-14 relative.
/// raso diagonalises the Gram matrix `X'X`, which limits accuracy, and this is
/// accepted. Measured over 200 seeded 100 x 110 inputs: worst relative error
/// 1.68e-14 (seed 75), median 1.31e-14, 199 of 200 above 1e-14. The bound of
/// 5e-14 is about three times that worst case.
#[test]
#[allow(clippy::approx_constant)] // upstream's literals, not pi and e
fn sklearn_singular_values_are_recovered() {
    let x = normal(100, 110, 52);
    let params = TruncatedSvd::new().n_components(3);
    let mut scores = params.fit_transform(x.view()).unwrap();
    let model = params.fit(x.view()).unwrap();
    for mut column in scores.columns_mut() {
        let norm = column.dot(&column).sqrt();
        column /= norm;
    }
    scores.column_mut(0).mapv_inplace(|v| v * 3.142);
    scores.column_mut(1).mapv_inplace(|v| v * 2.718);
    let rebuilt = scores.dot(model.components());
    let model = params.fit(rebuilt.view()).unwrap();
    relative(
        "singular values",
        &model.singular_values().to_vec(),
        &array![3.142, 2.718, 1.0].to_vec(),
        5e-14,
    );
}

#[test]
fn sklearn_truncated_svd_of_centered_data_is_pca() {
    let x = tfidf_like();
    let centered = &x - &x.mean_axis(Axis(0)).unwrap();
    let svd = TruncatedSvd::new().n_components(10);
    let svd_scores = svd.fit_transform(centered.view()).unwrap();
    let svd = svd.fit(centered.view()).unwrap();
    let pca = raso::projection::Pca::new().n_components(10);
    let pca_scores = pca.fit_transform(centered.view()).unwrap();
    let pca = pca.fit(centered.view()).unwrap();
    for (&a, &e) in svd_scores.iter().zip(&pca_scores) {
        close("score", a, e, 1e-9 * e.abs());
    }
    assert!(pca.mean().iter().all(|m| m.abs() < 1e-9));
    for (&a, &e) in svd.components().iter().zip(pca.components()) {
        close("component", a, e, 1e-7 * e.abs());
    }
}

#[test]
fn sklearn_fit_transform_equals_fit_then_transform() {
    let x = tfidf_like();
    let model = TruncatedSvd::new().n_components(5);
    let first = model.fit_transform(x.view()).unwrap();
    let second = model.fit(x.view()).unwrap().transform(x.view()).unwrap();
    for (&a, &e) in first.iter().zip(&second) {
        close("score", a, e, 1e-7 * e.abs());
    }
}
