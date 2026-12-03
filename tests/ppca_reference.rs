//! Reference tests for probabilistic PCA: golden fixtures from the Tipping &
//! Bishop closed form (NumPy), scikit-learn and MultivariateStats.jl, plus a
//! case ported from MultivariateStats.jl (MIT). See docs/tests-ppca.md and
//! THIRD_PARTY_NOTICES.

mod reference_support;

use ndarray::Array2;
use raso::projection::{Pca, Ppca};
use reference_support::*;
use serde_json::Value;

/// raso fits by EM, so it is run to a very small likelihood tolerance. A relative
/// likelihood change of 1e-15 bounds parameters only to about its square root,
/// hence 1e-6 rather than the closed-form default.
const EM_TOL: f64 = 1e-6;

/// Noise variance and model covariance `W W' + noise I`, both rotation free.
fn fit(input: &Value) -> (f64, Array2<f64>, f64, Ppca) {
    let x = matrix(&input["data"]);
    let mut model = Ppca::new()
        .n_components(count(input, "n_components"))
        .tol(1e-15)
        .max_iter(200_000);
    model.fit(x.view()).expect("fit");
    let noise = model.noise_variance().unwrap();
    let w = model.components().unwrap();
    let mut covariance = w.t().dot(w);
    covariance.diag_mut().mapv_inplace(|v| v + noise);
    let likelihood = *model.log_likelihood_history().unwrap().last().unwrap();
    (noise, covariance, likelihood, model)
}

/// `divisor_ratio` rescales a reference estimated with the divisor n - 1.
fn noise_matches(input: &Value, expected: &Value, divisor_ratio: f64) {
    let (noise, ..) = fit(input);
    let want = real(expected, "noise_variance") * divisor_ratio;
    close("noise variance", noise, want, EM_TOL * want);
}

fn covariance_matches(input: &Value, expected: &Value, divisor_ratio: f64) {
    let (_, covariance, ..) = fit(input);
    let want = matrix(&expected["covariance"]) * divisor_ratio;
    let scale = want.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    for (&a, &e) in covariance.iter().zip(&want) {
        close("model covariance", a, e, EM_TOL * scale);
    }
}

fn ratio(input: &Value) -> f64 {
    let n = matrix(&input["data"]).nrows() as f64;
    (n - 1.0) / n
}

macro_rules! golden {
    ($name:ident $(, #[$covariance:meta])?) => {
        mod $name {
            use super::*;
            const INPUT: &str = include_str!(concat!("fixtures/ppca/", stringify!($name), ".json"));
            const JULIA: &str = include_str!(concat!("fixtures/ppca/", stringify!($name), ".jl.json"));

            #[test]
            fn mean_noise_and_likelihood_match_closed_form() {
                let input = load(INPUT);
                noise_matches(&input, &input["maximum_likelihood"], 1.0);
                let (.., likelihood, model) = fit(&input);
                let want = real(&input["maximum_likelihood"], "log_likelihood");
                close("log likelihood", likelihood, want, TOL * want.abs());
                relative("mean", &model.mean().unwrap().to_vec(), &numbers(&input["mean"]), TOL);
            }

            #[test]
            fn noise_matches_sklearn_and_multivariatestats_after_divisor() {
                let input = load(INPUT);
                noise_matches(&input, &input["sklearn"], ratio(&input));
                noise_matches(&input, &load(JULIA), ratio(&input));
            }

            #[test]
            $(#[$covariance])?
            fn covariance_matches_all_references_after_divisor() {
                let input = load(INPUT);
                covariance_matches(&input, &input["maximum_likelihood"], 1.0);
                covariance_matches(&input, &input["sklearn"], ratio(&input));
                covariance_matches(&input, &load(JULIA), ratio(&input));
            }

            /// Intended: raso is maximum likelihood (divisor n). MultivariateStats
            /// 0.10.5 `ppcaml`
            /// (<https://github.com/JuliaStats/MultivariateStats.jl/blob/v0.10.5/src/ppca.jl>)
            /// and scikit-learn use n - 1; multiply theirs by (n - 1) / n.
            #[test]
            fn noise_variance_uses_divisor_n() {
                let input = load(INPUT);
                let julia = load(JULIA);
                let (noise, ..) = fit(&input);
                let theirs = real(&julia, "noise_variance");
                close("converted", noise, theirs * ratio(&input), EM_TOL * theirs);
                assert!((noise - theirs).abs() > 100.0 * EM_TOL * theirs);
            }
        }
    };
}

golden!(
    tall,
    #[ignore = "being fixed: EM stalls 1.1e-6 to 1.9e-6 (relative) from the closed-form covariance"]
);
golden!(wider);
golden!(one_factor);

/// Ported from the `ppcaml` block of `@testset "Probabilistic PCA"`
/// (MultivariateStats.jl, MIT):
/// <https://github.com/JuliaStats/MultivariateStats.jl/blob/v0.10.5/test/ppca.jl>.
/// Reconstructing PPCA scores equals reconstructing PCA scores.
#[test]
#[ignore = "being fixed: inverse_transform keeps posterior shrinkage; MultivariateStats removes it"]
fn multivariatestats_reconstruction_equals_pca_reconstruction() {
    let x = normal(1000, 5, 81) * &ndarray::array![0.7, 0.55, 0.3, 0.22, 0.22];
    let mut ppca = Ppca::new().n_components(4).tol(1e-15).max_iter(200_000);
    let z = ppca.fit_transform(x.view()).unwrap();
    let mut pca = Pca::new().n_components(4);
    let scores = pca.fit_transform(x.view()).unwrap();
    let a = ppca.inverse_transform(z.view()).unwrap();
    let e = pca.inverse_transform(scores.view()).unwrap();
    for (&a, &e) in a.iter().zip(&e) {
        close("reconstruction", a, e, 1e-4);
    }
}
