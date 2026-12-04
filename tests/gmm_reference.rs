//! Reference tests for Gaussian mixtures: golden fixtures from scikit-learn and
//! mclust on data with a reliably reachable optimum, plus cases ported from
//! scikit-learn (BSD-3-Clause). See docs/tests-gmm.md and THIRD_PARTY_NOTICES.

mod reference_support;

use ndarray::{Array2, Array3, Axis, array, concatenate};
use raso::cluster::{
    ClusterError, CovarianceType, Covariances, GaussianMixture, GaussianMixtureModel, Precisions,
};
use reference_support::*;
use serde_json::Value;

/// EM is iterative: a mean log likelihood change of 1e-14 bounds parameters only
/// to about its square root. The likelihood itself is flat at the optimum and is
/// held to the closed-form default.
const EM_TOL: f64 = 1e-6;

/// From a fixed start nothing is left to a stopping rule: the references agree
/// with each other to about 1e-13.
const TRACE_TOL: f64 = 1e-10;

const TYPES: [CovarianceType; 4] = [
    CovarianceType::Full,
    CovarianceType::Diag,
    CovarianceType::Spherical,
    CovarianceType::Tied,
];

fn covariance_type(name: &str) -> CovarianceType {
    match name {
        "full" => CovarianceType::Full,
        "diag" => CovarianceType::Diag,
        "spherical" => CovarianceType::Spherical,
        "tied" => CovarianceType::Tied,
        other => panic!("unknown covariance type {other}"),
    }
}

fn flat(v: &Value, out: &mut Vec<f64>) {
    match v.as_array() {
        Some(items) => items.iter().for_each(|i| flat(i, out)),
        None => out.push(v.as_f64().expect("number")),
    }
}

/// Covariances flattened with components reordered by `order`.
fn covariances(c: &Covariances, order: &[usize]) -> Vec<f64> {
    match c {
        Covariances::Full(a) => a.select(Axis(0), order).iter().copied().collect(),
        Covariances::Diag(a) => a.select(Axis(0), order).iter().copied().collect(),
        Covariances::Spherical(a) => a.select(Axis(0), order).to_vec(),
        Covariances::Tied(a) => a.iter().copied().collect(),
    }
}

fn golden(input: &str, reference: &str) {
    let (input, reference) = (load(input), load(reference));
    let x = matrix(&input["data"]);
    let k = count(&input, "n_components");
    for run in reference["runs"].as_array().expect("runs") {
        let name = text(run, "covariance_type");
        let model = GaussianMixture::new()
            .n_components(k)
            .covariance_type(covariance_type(name))
            .reg_covar(real(&input, "reg_covar"))
            .tol(1e-14)
            .max_iter(5000)
            .n_init(10);
        let model = model.fit(x.view()).expect("fit");
        assert!(model.converged(), "{name}");
        let means = model.means();
        let expected_means = matrix(&run["means"]);
        // order[j] is raso's component matching reference component j.
        let order: Vec<usize> = expected_means
            .rows()
            .into_iter()
            .map(|e| {
                let gap = |i: &usize| (&means.row(*i) - &e).mapv(|v| v * v).sum();
                (0..k).min_by(|a, b| gap(a).total_cmp(&gap(b))).unwrap()
            })
            .collect();
        let mut seen = order.clone();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), k, "{name}: components do not match one to one");
        let scale = x.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        columns(
            "means",
            &means.select(Axis(0), &order),
            &expected_means,
            EM_TOL * scale,
        );
        values_close(
            &format!("{name} weights"),
            &model.weights().select(Axis(0), &order).to_vec(),
            &numbers(&run["weights"]),
            EM_TOL,
            1.0,
        );
        let mut expected = Vec::new();
        flat(&run["covariances"], &mut expected);
        let largest = expected.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        values_close(
            &format!("{name} covariances"),
            &covariances(model.covariances(), &order),
            &expected,
            EM_TOL,
            largest,
        );
        columns(
            "responsibilities",
            &model
                .predict_proba(x.view())
                .unwrap()
                .select(Axis(1), &order),
            &matrix(&run["responsibilities"]),
            EM_TOL,
        );
        let total = model.score_samples(x.view()).unwrap().sum();
        let want = real(run, "log_likelihood");
        close(
            &format!("{name} log likelihood"),
            total,
            want,
            TOL * want.abs(),
        );
        for (criterion, actual) in [("bic", model.bic(x.view())), ("aic", model.aic(x.view()))] {
            if let Some(want) = run[criterion].as_f64() {
                close(
                    &format!("{name} {criterion}"),
                    actual.unwrap(),
                    want,
                    TOL * want.abs(),
                );
            }
        }
    }
}

fn columns(label: &str, a: &Array2<f64>, e: &Array2<f64>, atol: f64) {
    assert_eq!(a.dim(), e.dim(), "{label}");
    for (&a, &e) in a.iter().zip(e) {
        close(label, a, e, atol);
    }
}

macro_rules! golden {
    ($name:ident $(, $r:ident)?) => {
        mod $name {
            use super::*;
            const INPUT: &str = include_str!(concat!("fixtures/gmm/", stringify!($name), ".json"));
            #[test]
            fn matches_sklearn() {
                golden(INPUT, INPUT);
            }
            $(
                #[test]
                fn $r() {
                    golden(INPUT, include_str!(concat!("fixtures/gmm/", stringify!($name), ".r.json")));
                }
            )?
        }
    };
}

golden!(single_component, matches_mclust);
golden!(separated, matches_mclust);
golden!(overlapping, matches_mclust);
golden!(regularised);

// ---------------------------------------------------------------- ported cases
// https://github.com/scikit-learn/scikit-learn/blob/1.9.1/sklearn/mixture/tests/test_gaussian_mixture.py
// (BSD-3-Clause). Upstream starts from true parameters; raso initialises itself.

/// Two well-separated groups, like upstream's `RandomData`.
fn two_groups(scale: f64) -> (Array2<f64>, Vec<i64>) {
    let a = normal(80, 2, 93);
    let b = normal(120, 2, 94) + &array![scale * 0.7, scale * 0.4];
    let x = concatenate(Axis(0), &[a.view(), b.view()]).unwrap();
    (x, (0..200).map(|i| i64::from(i >= 80)).collect())
}

fn model(kind: CovarianceType) -> GaussianMixture {
    GaussianMixture::new().n_components(2).covariance_type(kind)
}

/// `test_bic_1d_1component`.
#[test]
fn sklearn_one_dimensional_single_component_bic_ignores_covariance_type() {
    let x = normal(100, 1, 95);
    let bic = |kind| {
        let gmm = GaussianMixture::new().covariance_type(kind);
        gmm.fit(x.view()).unwrap().bic(x.view()).unwrap()
    };
    let full = bic(CovarianceType::Full);
    for kind in TYPES {
        close("bic", bic(kind), full, 1.5e-7);
    }
}

/// `test_gaussian_mixture_aic_bic`: close to the standard Gaussian entropy.
/// Upstream bounds the difference from above only; here it is bounded both ways.
#[test]
fn sklearn_information_criteria_approach_gaussian_entropy() {
    let (n, d) = (50, 3);
    let x = normal(n, d, 96);
    let centered = &x - &x.mean_axis(Axis(0)).unwrap();
    let c = centered.t().dot(&centered) / n as f64;
    let det = c[[0, 0]] * (c[[1, 1]] * c[[2, 2]] - c[[1, 2]] * c[[2, 1]])
        - c[[0, 1]] * (c[[1, 0]] * c[[2, 2]] - c[[1, 2]] * c[[2, 0]])
        + c[[0, 2]] * (c[[1, 0]] * c[[2, 1]] - c[[1, 1]] * c[[2, 0]]);
    let entropy = 0.5 * (det.ln() + d as f64 * (1.0 + (2.0 * std::f64::consts::PI).ln()));
    for kind in TYPES {
        let gmm = model(kind).max_iter(200);
        let gmm = gmm.fit(x.view()).unwrap();
        // Free parameters of a two-component, three-dimensional mixture.
        let parameters = 7.0
            + match kind {
                CovarianceType::Full => 12.0,
                CovarianceType::Tied => 6.0,
                CovarianceType::Diag => 6.0,
                CovarianceType::Spherical => 2.0,
            };
        let bound = d as f64 / (n as f64).sqrt();
        let base = 2.0 * n as f64 * entropy;
        let aic = base + 2.0 * parameters;
        assert!((gmm.aic(x.view()).unwrap() - aic).abs() / (n as f64) < bound);
        let bic = base + (n as f64).ln() * parameters;
        assert!((gmm.bic(x.view()).unwrap() - bic).abs() / (n as f64) < bound);
    }
}

/// `test_score` and `test_score_samples`.
#[test]
fn sklearn_further_iterations_raise_the_score() {
    let (x, _) = two_groups(7.0);
    let mean_score = |iterations: usize| {
        let gmm = model(CovarianceType::Full)
            .reg_covar(0.0)
            .max_iter(iterations)
            .tol(0.0);
        let gmm = gmm.fit(x.view()).unwrap();
        let scores = gmm.score_samples(x.view()).unwrap();
        assert_eq!(scores.len(), x.nrows());
        close(
            "lower bound",
            gmm.lower_bound(),
            scores.mean().unwrap(),
            1e-9,
        );
        scores.mean().unwrap()
    };
    assert!(mean_score(100) >= mean_score(1));
}

/// `test_monotonic_likelihood`. raso has no warm start; fits with a growing
/// iteration limit follow the same deterministic path.
#[test]
fn sklearn_likelihood_never_decreases() {
    let (x, _) = two_groups(3.0);
    for kind in TYPES {
        let mut previous = f64::NEG_INFINITY;
        for iterations in 1..=60 {
            let gmm = model(kind).reg_covar(0.0).max_iter(iterations).tol(1e-7);
            let gmm = gmm.fit(x.view()).unwrap();
            let current = gmm.lower_bound();
            assert!(current >= previous - 1e-12, "{kind:?} at {iterations}");
            previous = current;
        }
    }
}

/// `test_regularisation`: degenerate groups need `reg_covar`.
#[test]
fn sklearn_degenerate_groups_need_regularisation() {
    let x = Array2::from_shape_fn((10, 5), |(i, _)| f64::from(u8::from(i < 5)));
    for kind in TYPES {
        assert!(
            model(kind).reg_covar(0.0).fit(x.view()).is_err(),
            "{kind:?}"
        );
        assert!(
            model(kind).reg_covar(1e-6).fit(x.view()).is_ok(),
            "{kind:?}"
        );
    }
}

/// `test_gaussian_mixture_single_component_stable`, without sampling.
#[test]
fn sklearn_single_component_fits_three_samples() {
    assert!(GaussianMixture::new().fit(normal(3, 2, 97).view()).is_ok());
}

// ------------------------------------------------- traces from fixed starts

/// scikit-learn's `precisions_init` layout for one covariance type.
fn precisions(kind: CovarianceType, v: &Value) -> Precisions {
    let mut values = Vec::new();
    flat(v, &mut values);
    let rows = v.as_array().expect("array").len();
    match kind {
        CovarianceType::Full => {
            let d = v[0].as_array().expect("matrix").len();
            Precisions::Full(Array3::from_shape_vec((rows, d, d), values).unwrap())
        }
        CovarianceType::Tied => Precisions::Tied(matrix(v)),
        CovarianceType::Diag => Precisions::Diag(matrix(v)),
        CovarianceType::Spherical => Precisions::Spherical(values.into()),
    }
}

/// EM started from given weights, means and precisions, without regularisation.
fn from_start(x: &Array2<f64>, run: &Value, max_iter: usize, tol: f64) -> GaussianMixtureModel {
    let kind = covariance_type(text(run, "covariance_type"));
    let means = matrix(&run["means_init"]);
    let model = GaussianMixture::new()
        .n_components(means.nrows())
        .covariance_type(kind)
        .reg_covar(0.0)
        .weights_init(vector(&run["weights_init"]))
        .means_init(means)
        .precisions_init(precisions(kind, &run["precisions_init"]))
        .max_iter(max_iter)
        .tol(tol);
    model.fit(x.view()).expect("fit")
}

/// Weights, means and covariances in the references' component order.
fn state_matches(label: &str, model: &GaussianMixtureModel, expected: &Value) {
    let order: Vec<usize> = (0..model.weights().len()).collect();
    let mut want = Vec::new();
    flat(&expected["covariances"], &mut want);
    for (name, actual, want) in [
        (
            "weights",
            model.weights().to_vec(),
            numbers(&expected["weights"]),
        ),
        (
            "means",
            model.means().iter().copied().collect(),
            matrix(&expected["means"]).iter().copied().collect(),
        ),
        (
            "covariances",
            covariances(model.covariances(), &order),
            want,
        ),
    ] {
        let scale = want.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        values_close(&format!("{label} {name}"), &actual, &want, TRACE_TOL, scale);
    }
}

fn mean_score(model: &GaussianMixtureModel, x: &Array2<f64>) -> f64 {
    model.score_samples(x.view()).unwrap().mean().unwrap()
}

/// Parameters after 1 and 5 iterations against scikit-learn from the same start
/// and mclust `me` (`.r.json`, only run) started from the initial
/// responsibilities; and scikit-learn's state at `tol = 1e-6` against raso's
/// after the same number of iterations (where each stops is checked below).
fn trace(input: &str, mclust: &str) {
    let (input, mclust) = (load(input), load(mclust));
    let x = matrix(&input["data"]);
    for (run, theirs) in input["runs"]
        .as_array()
        .expect("runs")
        .iter()
        .zip(mclust["runs"].as_array().expect("runs"))
    {
        let kind = text(run, "covariance_type");
        assert_eq!(kind, text(theirs, "covariance_type"));
        for (i, state) in run["states"].as_array().expect("states").iter().enumerate() {
            let iterations = count(state, "n_iter");
            let label = format!("{kind}, {iterations} iterations");
            let model = from_start(&x, run, iterations, 0.0);
            state_matches(&label, &model, state);
            assert_eq!(model.n_iter(), iterations, "{label}");
            let score = real(state, "score");
            close(&label, mean_score(&model, &x), score, TOL * score.abs());
            if let Some(other) = theirs["states"].as_array().expect("states").get(i) {
                assert_eq!(count(other, "max_iter"), iterations);
                state_matches(&format!("mclust {label}"), &model, other);
            }
        }
    }
}

const TRACES: [(&str, &str); 2] = [
    (
        include_str!("fixtures/gmm/trace_overlapping.json"),
        include_str!("fixtures/gmm/trace_overlapping.r.json"),
    ),
    (
        include_str!("fixtures/gmm/trace_separated.json"),
        include_str!("fixtures/gmm/trace_separated.r.json"),
    ),
];

#[test]
fn trace_overlapping() {
    trace(TRACES[0].0, TRACES[0].1);
}

#[test]
fn trace_separated() {
    trace(TRACES[1].0, TRACES[1].1);
}

/// raso follows scikit-learn 1.9.1's iteration ordering and convergence test
/// (<https://github.com/scikit-learn/scikit-learn/blob/1.9.1/sklearn/mixture/_base.py>).
/// On these well-conditioned fits from matching initial parameters, `n_iter`, the
/// convergence flag and the parameters agree numerically at several tolerances,
/// including where the iteration cap stops EM first. Degenerate fits can differ;
/// see the two cases below.
#[test]
fn convergence_stops_where_sklearn_does() {
    for (input, _) in TRACES {
        let input = load(input);
        let x = matrix(&input["data"]);
        for run in input["runs"].as_array().expect("runs") {
            for state in run["states"].as_array().expect("states") {
                let (max_iter, tol) = (count(state, "max_iter"), real(state, "tol"));
                let label = format!(
                    "{}, max_iter {max_iter}, tol {tol:e}",
                    text(run, "covariance_type")
                );
                let model = from_start(&x, run, max_iter, tol);
                assert_eq!(model.n_iter(), count(state, "n_iter"), "{label}");
                assert_eq!(
                    model.converged(),
                    state["converged"].as_bool().expect("flag"),
                    "{label}"
                );
                state_matches(&label, &model, state);
            }
        }
    }
}

/// A documented difference: raso re-anchors an empty component on an
/// observation. Here the second component starts with weight 0 far from the
/// data; scikit-learn 1.9.1, run on the same input, returns means `[0, 0]`.
#[test]
fn an_empty_component_is_re_anchored_on_an_observation() {
    let model = GaussianMixture::new()
        .n_components(2)
        .covariance_type(CovarianceType::Diag)
        .weights_init(array![1.0, 0.0])
        .means_init(array![[-1.0], [100.0]])
        .precisions_init(Precisions::Diag(array![[1.0], [1.0]]))
        .reg_covar(1e-6)
        .tol(1e6)
        .max_iter(1);
    let model = model
        .fit(array![[-2.0], [-1.0], [1.0], [2.0]].view())
        .unwrap();
    let means = model.means();
    close("first mean", means[[0, 0]], 0.0, 1e-12);
    close("re-anchored mean", means[[1, 0]], 2.0, 1e-12);
    assert!(model.weights()[1] < 1e-12);
}

/// A documented difference: without regularisation a component that collapses
/// onto one point is an error. scikit-learn 1.9.1 completes the same two
/// iterations, with a variance of 4.5e-28 for that component.
#[test]
fn a_collapsed_component_without_regularisation_is_an_error() {
    let outcome = GaussianMixture::new()
        .n_components(2)
        .weights_init(array![0.5, 0.5])
        .means_init(array![[0.0], [10.0]])
        .precisions_init(Precisions::Full(Array3::from_elem((2, 1, 1), 1.0)))
        .reg_covar(0.0)
        .tol(1e6)
        .max_iter(2)
        .fit(array![[0.0], [1.0], [10.0]].view())
        .map(|_| ());
    assert!(
        matches!(outcome, Err(ClusterError::NumericalError(_))),
        "{outcome:?}"
    );
}

/// Intended: raso's `lower_bound` is the mean log likelihood of the parameters
/// it returns. scikit-learn 1.9.1 `BaseMixture.fit_predict`
/// (<https://github.com/scikit-learn/scikit-learn/blob/1.9.1/sklearn/mixture/_base.py>)
/// reports `lower_bound_` from the E step before the final M step: on these fits
/// raso's after one iteration fewer. The two need not be within `tol`. Its value
/// stays in the fixture.
#[test]
fn lower_bound_belongs_to_the_returned_parameters() {
    for (input, _) in TRACES {
        let input = load(input);
        let x = matrix(&input["data"]);
        for run in input["runs"].as_array().expect("runs") {
            let state = &run["states"][1];
            assert_eq!(count(state, "n_iter"), 5);
            let (four, five) = (from_start(&x, run, 4, 0.0), from_start(&x, run, 5, 0.0));
            let own = mean_score(&five, &x);
            close("own", five.lower_bound(), own, TOL * own.abs());
            // scikit-learn's score of the same parameters: the bound its next E
            // step would compute.
            let next = real(state, "score");
            close("next", five.lower_bound(), next, TOL * next.abs());
            let theirs = real(state, "lower_bound");
            close("stale", four.lower_bound(), theirs, TOL * theirs.abs());
        }
    }
}

// BATCH 2 PENDING: awaiting replacement by Sonnet; see the commit message and
// the PR's pending list. Do not merge while this block exists.
/*
/// `test_gaussian_mixture_predict_predict_proba` and `..._fit_predict`.
#[test]
fn sklearn_predict_is_the_argmax_of_predict_proba() {
    let (x, truth) = two_groups(50.0);
    for kind in TYPES {
        let mut gmm = model(kind);
        assert!(gmm.predict(x.view()).is_err());
        let labels = wide(gmm.fit(x.view()).unwrap().predict(x.view()).unwrap());
        let proba = gmm.predict_proba(x.view()).unwrap();
        for (i, &l) in labels.iter().enumerate() {
            assert!(proba.row(i).iter().all(|&p| p <= proba[[i, l as usize]]));
        }
        assert_eq!(partition(&labels), partition(&truth));
    }
}

/// `test_gaussian_mixture_predict_predict_proba`, on upstream's `RandomData`
/// and its true parameters as the start.
/// <https://github.com/scikit-learn/scikit-learn/blob/1.9.1/sklearn/mixture/tests/test_gaussian_mixture.py>
/// (BSD-3-Clause).
#[test]
fn sklearn_predict_agrees_with_predict_proba_from_the_true_parameters() {
    let input = load(include_str!("fixtures/gmm/sklearn_random_data_input.json"));
    let truth = integers(&input["truth"]);
    for name in ["full", "diag", "spherical", "tied"] {
        let kind = covariance_type(name);
        let data = &input["types"][name];
        let x = matrix(&data["data"]);
        let mut model = GaussianMixture::new()
            .n_components(2)
            .covariance_type(kind)
            .weights_init(vector(&input["weights"]))
            .means_init(matrix(&input["means"]))
            .precisions_init(precisions(kind, &data["precisions"]));
        assert!(model.predict(x.view()).is_err());
        model.fit(x.view()).unwrap();
        let labels = wide(model.predict(x.view()).unwrap().to_vec());
        let probabilities = model.predict_proba(x.view()).unwrap();
        for (row, &label) in probabilities.rows().into_iter().zip(&labels) {
            assert!(row.iter().all(|&p| p <= row[label as usize]));
        }
        let score = adjusted_rand(&labels, &truth);
        assert!(score > 0.95, "{name}: adjusted Rand index {score}");
    }
}
*/
