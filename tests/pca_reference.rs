//! Reference tests for PCA: golden fixtures from scikit-learn and R, plus cases
//! ported from scikit-learn. See docs/tests-pca.md and THIRD_PARTY_NOTICES.
//!
//! Ported cases come from scikit-learn (BSD-3-Clause), file
//! `sklearn/decomposition/tests/test_pca.py`, at
//! <https://github.com/scikit-learn/scikit-learn/blob/1.9.1/sklearn/decomposition/tests/test_pca.py>.
//! Upstream draws data from NumPy's generator; most of these use seeded ChaCha8
//! draws of the same kind instead, because the asserted properties hold for any
//! draw. Where a tolerance depends on the draw, upstream's input is a fixture.

use ndarray::{Array1, Array2, Axis, array, s};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal, Uniform};
use raso::projection::{Pca, PcaModel};
use serde_json::Value;

/// Default relative tolerance for deterministic linear algebra.
const TOL: f64 = 1e-9;
/// Variances below this fraction of the largest are rounding noise: their
/// values and axes are arbitrary, so only their smallness is checked. Every
/// genuine variance in the fixtures is above 1e-13 of the largest.
const NULL: f64 = 1e-20;

fn load(text: &str) -> Value {
    serde_json::from_str(text).expect("fixture is valid JSON")
}

fn vector(v: &Value) -> Array1<f64> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|x| x.as_f64().expect("number"))
        .collect()
}

fn matrix(v: &Value) -> Array2<f64> {
    let rows: Vec<Array1<f64>> = v.as_array().expect("rows").iter().map(vector).collect();
    let width = rows[0].len();
    Array2::from_shape_fn((rows.len(), width), |(i, j)| rows[i][j])
}

fn close(label: &str, actual: f64, expected: f64, allowed: f64) {
    assert!(
        (actual - expected).abs() <= allowed,
        "{label}: got {actual:e}, expected {expected:e}, allowed {allowed:e}"
    );
}

struct Reference {
    mean: Array1<f64>,
    components: Array2<f64>,
    variance: Array1<f64>,
    ratio: Array1<f64>,
    train_scores: Array2<f64>,
    test_scores: Array2<f64>,
}

impl Reference {
    fn read(v: &Value) -> Self {
        Self {
            mean: vector(&v["mean"]),
            components: matrix(&v["components"]),
            variance: vector(&v["explained_variance"]),
            ratio: vector(&v["explained_variance_ratio"]),
            train_scores: matrix(&v["train_scores"]),
            test_scores: matrix(&v["test_scores"]),
        }
    }
}

fn fit(input: &Value) -> Reference {
    let train = matrix(&input["train"]);
    let test = matrix(&input["test"]);
    let k = input["n_components"].as_u64().expect("k") as usize;
    let model = Pca::new().n_components(k);
    let train_scores = model.fit_transform(train.view()).expect("fit");
    let model = model.fit(train.view()).expect("fit");
    Reference {
        mean: model.mean().clone(),
        components: model.components().clone(),
        variance: model.explained_variance().clone(),
        ratio: model.explained_variance_ratio().clone(),
        train_scores,
        test_scores: model.transform(test.view()).expect("transform"),
    }
}

/// Compare two decompositions, allowing each component's sign to differ.
/// `scores_tol` is relative to the largest magnitude in the score column.
fn compare(actual: &Reference, expected: &Reference, scores_tol: f64) {
    for (j, (&a, &e)) in actual.mean.iter().zip(&expected.mean).enumerate() {
        // A mean is accurate to a few ulps of its own magnitude.
        close(&format!("mean[{j}]"), a, e, 1e-14 * e.abs().max(1.0));
    }
    assert_eq!(actual.components.dim(), expected.components.dim());
    let largest = expected.variance[0];
    for (c, &e) in expected.variance.iter().enumerate() {
        let a = actual.variance[c];
        if e <= NULL * largest {
            assert!(a <= 1e-12 * largest, "null variance[{c}] = {a:e}");
            continue;
        }
        close(&format!("variance[{c}]"), a, e, TOL * e);
        let r = expected.ratio[c];
        close(&format!("ratio[{c}]"), actual.ratio[c], r, TOL * r);
        let sign = actual
            .components
            .row(c)
            .dot(&expected.components.row(c))
            .signum();
        // Components are unit vectors, so an absolute bound is relative.
        for (j, (&a, &e)) in actual
            .components
            .row(c)
            .iter()
            .zip(expected.components.row(c))
            .enumerate()
        {
            close(&format!("component[{c},{j}]"), sign * a, e, TOL);
        }
        for (name, a, e) in [
            ("train", &actual.train_scores, &expected.train_scores),
            ("test", &actual.test_scores, &expected.test_scores),
        ] {
            let scale = e.column(c).iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            for (i, (&a, &e)) in a.column(c).iter().zip(e.column(c)).enumerate() {
                close(
                    &format!("{name} score[{i},{c}]"),
                    sign * a,
                    e,
                    scores_tol * scale,
                );
            }
        }
    }
}

fn fixture(sklearn: &str, r: &str, scores_tol: f64) {
    let sklearn = load(sklearn);
    let actual = fit(&sklearn);
    let from_sklearn = Reference::read(&sklearn);
    let from_r = Reference::read(&load(r));
    // The two references must agree before either is used as evidence.
    compare(&from_r, &from_sklearn, scores_tol);
    compare(&actual, &from_sklearn, scores_tol);
    compare(&actual, &from_r, scores_tol);
}

/// raso documents a largest-magnitude-positive sign rule, which is also
/// scikit-learn's. prcomp makes no sign promise, so only sklearn is compared.
fn signs(sklearn: &str) {
    let input = load(sklearn);
    let expected = Reference::read(&input);
    let actual = fit(&input);
    for (c, &v) in expected.variance.iter().enumerate() {
        if v > NULL * expected.variance[0] {
            let dot = actual.components.row(c).dot(&expected.components.row(c));
            assert!(
                dot > 0.0,
                "component {c} has the opposite sign to scikit-learn"
            );
        }
    }
}

macro_rules! golden {
    ($name:ident, $file:literal, $scores_tol:expr) => {
        mod $name {
            use super::*;
            const SKLEARN: &str = include_str!(concat!("fixtures/pca/", $file, ".json"));
            const R: &str = include_str!(concat!("fixtures/pca/", $file, ".r.json"));
            #[test]
            fn matches_sklearn_and_prcomp() {
                fixture(SKLEARN, R, $scores_tol);
            }
            #[test]
            fn component_signs_match_sklearn() {
                signs(SKLEARN);
            }
        }
    };
}

golden!(tall, "tall", TOL);
golden!(wide, "wide", TOL);
golden!(rank_deficient, "rank_deficient", TOL);
golden!(anisotropic, "anisotropic", TOL);
// Values near 1e8 are spaced 1.5e-8 apart, so centering carries a mean rounding
// error of that order into unit-scale scores; sklearn and prcomp themselves
// differ by 1e-8 relative here.
golden!(large_offset, "large_offset", 1e-7);
golden!(truncated, "truncated", TOL);

// ---------------------------------------------------------------- ported cases

fn normal(rows: usize, cols: usize, seed: u64) -> Array2<f64> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    Array2::from_shape_simple_fn((rows, cols), || StandardNormal.sample(&mut rng))
}

fn allclose(actual: &Array2<f64>, expected: &Array2<f64>, rtol: f64, atol: f64) {
    assert_eq!(actual.dim(), expected.dim());
    for (&a, &e) in actual.iter().zip(expected) {
        close("element", a, e, atol + rtol * e.abs());
    }
}

fn sample_variance(x: &Array2<f64>) -> Array1<f64> {
    x.var_axis(Axis(0), 1.0)
}

/// Ported from `test_pca` (scikit-learn, BSD-3-Clause, tag 1.9.1; URL above).
/// The covariance/precision assertions have no raso counterpart.
#[test]
fn sklearn_fit_transform_agrees_with_fit_then_transform() {
    let x = normal(150, 4, 1);
    for k in 1..4 {
        let model = Pca::new().n_components(k);
        let separate = model.fit(x.view()).unwrap().transform(x.view()).unwrap();
        assert_eq!(separate.ncols(), k);
        let combined = model.fit_transform(x.view()).unwrap();
        let model = model.fit(x.view()).unwrap();
        allclose(&separate, &combined, 1e-7, 0.0);
        allclose(&model.transform(x.view()).unwrap(), &combined, 1e-7, 0.0);
    }
}

/// Ported from `test_pca_explained_variance_empirical` (same source). The
/// comparison with an independent eigensolver is covered by the fixtures.
#[test]
fn sklearn_explained_variance_equals_empirical_score_variance() {
    for (rows, cols) in [(100, 80), (10, 100)] {
        let x = normal(rows, cols, 2);
        let model = Pca::new().n_components(2);
        let scores = model.fit_transform(x.view()).unwrap();
        let model = model.fit(x.view()).unwrap();
        let empirical = sample_variance(&scores);
        for (&a, &e) in model.explained_variance().iter().zip(&empirical) {
            close("variance", a, e, 1e-7 * e);
        }
    }
}

/// Ported from `test_pca_singular_values` (same source). raso exposes variances,
/// so singular values are `sqrt(explained_variance * (n - 1))`.
#[test]
#[allow(clippy::approx_constant)] // upstream's literals, not pi and e
fn sklearn_singular_values_are_score_norms_and_are_recovered() {
    let singular =
        |m: &PcaModel, n: usize| m.explained_variance().mapv(|v| (v * (n - 1) as f64).sqrt());
    let x = normal(100, 80, 3);
    let model = Pca::new().n_components(2);
    let scores = model.fit_transform(x.view()).unwrap();
    let model = model.fit(x.view()).unwrap();
    let values = singular(&model, 100);
    let frobenius: f64 = scores.iter().map(|v| v * v).sum();
    close(
        "frobenius",
        values.dot(&values),
        frobenius,
        1e-7 * frobenius,
    );
    for (c, &v) in values.iter().enumerate() {
        let norm = scores.column(c).dot(&scores.column(c)).sqrt();
        close("score norm", v, norm, 1e-7 * norm);
    }

    let x = normal(100, 110, 4);
    let params = Pca::new().n_components(3);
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
    for (&a, e) in singular(&model, 100).iter().zip([3.142, 2.718, 1.0]) {
        close("recovered singular value", a, e, 1e-7 * e);
    }
}

/// Ported from `test_pca_check_projection` (same source).
#[test]
fn sklearn_held_out_point_projects_onto_the_leading_axis() {
    let mut x = normal(100, 3, 5) * 0.1;
    for mut row in x.slice_mut(s![..10, ..]).rows_mut() {
        row += &array![3.0, 4.0, 5.0];
    }
    let held_out = normal(1, 3, 6) * 0.1 + &array![3.0, 4.0, 5.0];
    let model = Pca::new().n_components(2);
    let mut y = model
        .fit(x.view())
        .unwrap()
        .transform(held_out.view())
        .unwrap();
    let norm = y.iter().map(|v| v * v).sum::<f64>().sqrt();
    y /= norm;
    close("leading coordinate", y[[0, 0]].abs(), 1.0, 5e-3);
}

/// Ported from `test_pca_check_projection_list` (same source).
#[test]
fn sklearn_two_point_projection_is_centered() {
    let x = array![[1.0, 0.0], [0.0, 1.0]];
    let y = Pca::new().n_components(1).fit_transform(x.view()).unwrap();
    assert_eq!(y.dim(), (2, 1));
    close("mean", y.mean().unwrap(), 0.0, 1e-12);
    close("std", y.std(0.0), 0.71, 5e-3 * 0.71);
}

/// Ported from `test_pca_inverse`, `whiten=False` (same source). The upstream
/// tolerance depends on the particular draw, so upstream's own input is used
/// (written by `tests/fixtures/generate/pca.py`).
#[test]
fn sklearn_inverse_transform_recovers_nearly_rank_two_data() {
    let input = load(include_str!("fixtures/pca/sklearn_inverse_input.json"));
    let x = matrix(&input["data"]);
    let model = Pca::new().n_components(2);
    let scores = model.fit_transform(x.view()).unwrap();
    let model = model.fit(x.view()).unwrap();
    let rebuilt = model.inverse_transform(scores.view()).unwrap();
    allclose(&rebuilt, &x, 5e-6, 0.0);
    allclose(&rebuilt, &matrix(&input["reconstruction"]), TOL, 0.0);
}

/// Ported from `test_pca_validation` (same source): component counts outside
/// `1..=min(n, d)`. Solver-specific cases and messages are omitted.
#[test]
fn sklearn_out_of_range_component_counts_are_rejected() {
    let wide = array![[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]];
    for data in [wide.clone(), wide.t().to_owned()] {
        for k in [0, 3] {
            assert!(
                Pca::new().n_components(k).fit(data.view()).is_err(),
                "k={k}"
            );
        }
    }
}

/// Ported from `test_n_components_none` (same source). raso has no "all
/// components" default, so this requests `min(n, d)` for both orientations.
#[test]
fn sklearn_full_rank_request_is_accepted_for_both_orientations() {
    let x = normal(150, 4, 8);
    for data in [x.clone(), x.t().to_owned()] {
        let model = Pca::new().n_components(4);
        let model = model.fit(data.view()).unwrap();
        assert_eq!(model.components().nrows(), 4);
    }
}

/// Ported from the `rank_deficient` branches of `test_pca_solver_equivalence`
/// (same source). With one solver, what carries over is finiteness, ordering,
/// reconstruction and the transform fixed point.
#[test]
fn sklearn_rank_deficient_data_round_trips() {
    for (n, d) in [(100, 30), (30, 100)] {
        let rank = 15;
        let x = normal(n + 10, rank, 9).dot(&normal(rank, d, 10));
        let train = x.slice(s![..n, ..]);
        let test = x.slice(s![n.., ..]);
        let model = Pca::new().n_components(n.min(d));
        let scores = model.fit_transform(train).unwrap();
        let model = model.fit(train).unwrap();
        assert!(scores.iter().all(|v| v.is_finite()));
        let variance = model.explained_variance();
        assert!(variance.iter().all(|&v| v >= 0.0));
        assert!(variance.windows(2).into_iter().all(|w| w[0] >= w[1]));
        // Held-out rows share the training row space, so they reconstruct.
        let encoded = model.transform(test).unwrap();
        let rebuilt = model.inverse_transform(encoded.view()).unwrap();
        allclose(&rebuilt, &test.to_owned(), 1e-12, 1e-10);
        let again = model.transform(rebuilt.view()).unwrap();
        allclose(&again, &encoded, 1e-12, 1e-10);
    }
}

/// Ported from `test_pca_deterministic_output` (same source).
#[test]
fn sklearn_repeated_fits_give_identical_output() {
    let mut rng = ChaCha8Rng::seed_from_u64(11);
    let uniform = Uniform::new(0.0, 1.0).unwrap();
    let x = Array2::from_shape_simple_fn((10, 10), || uniform.sample(&mut rng));
    let first = Pca::new().n_components(2).fit_transform(x.view()).unwrap();
    for _ in 0..20 {
        assert_eq!(
            Pca::new().n_components(2).fit_transform(x.view()).unwrap(),
            first
        );
    }
}

/// Ported from `test_variance_correctness` (same source), at 1000 x 40 rather
/// than 1000 x 200 to keep the Jacobi solve quick in debug builds.
#[test]
fn sklearn_variance_over_ratio_is_total_variance() {
    let x = normal(1000, 40, 12);
    let model = Pca::new().n_components(40);
    let model = model.fit(x.view()).unwrap();
    let total = sample_variance(&x).sum();
    for (&v, &r) in model
        .explained_variance()
        .iter()
        .zip(model.explained_variance_ratio())
    {
        close("total variance", v / r, total, 1e-7 * total);
    }
}
