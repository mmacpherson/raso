//! Reference tests for Gaussian mixtures: golden fixtures from scikit-learn and
//! mclust on data with a reliably reachable optimum, plus cases ported from
//! scikit-learn (BSD-3-Clause). See docs/tests-gmm.md and THIRD_PARTY_NOTICES.

mod reference_support;

use ndarray::{Array2, Axis, array, concatenate};
use raso::cluster::{CovarianceType, Covariances, GaussianMixture};
use reference_support::*;
use serde_json::Value;

/// EM is iterative: a mean log likelihood change of 1e-14 bounds parameters only
/// to about its square root. The likelihood itself is flat at the optimum and is
/// held to the closed-form default.
const EM_TOL: f64 = 1e-6;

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
        let mut model = GaussianMixture::new()
            .n_components(k)
            .covariance_type(covariance_type(name))
            .reg_covar(real(&input, "reg_covar"))
            .tol(1e-14)
            .max_iter(5000)
            .n_init(10);
        model.fit(x.view()).expect("fit");
        assert!(model.converged(), "{name}");
        let means = model.means().unwrap();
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
            &model.weights().unwrap().select(Axis(0), &order).to_vec(),
            &numbers(&run["weights"]),
            EM_TOL,
            1.0,
        );
        let mut expected = Vec::new();
        flat(&run["covariances"], &mut expected);
        let largest = expected.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        values_close(
            &format!("{name} covariances"),
            &covariances(model.covariances().unwrap(), &order),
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

/// `test_bic_1d_1component`.
#[test]
fn sklearn_one_dimensional_single_component_bic_ignores_covariance_type() {
    let x = normal(100, 1, 95);
    let bic = |kind| {
        let mut gmm = GaussianMixture::new().covariance_type(kind);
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
        let mut gmm = model(kind).max_iter(200);
        gmm.fit(x.view()).unwrap();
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
        let mut gmm = model(CovarianceType::Full)
            .reg_covar(0.0)
            .max_iter(iterations)
            .tol(0.0);
        let scores = gmm.fit(x.view()).unwrap().score_samples(x.view()).unwrap();
        assert_eq!(scores.len(), x.nrows());
        close(
            "lower bound",
            gmm.lower_bound().unwrap(),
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
            let mut gmm = model(kind).reg_covar(0.0).max_iter(iterations).tol(1e-7);
            gmm.fit(x.view()).unwrap();
            let current = gmm.lower_bound().unwrap();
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
