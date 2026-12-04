//! Reference tests for probabilistic PCA: golden fixtures from the Tipping &
//! Bishop closed form (NumPy), scikit-learn and MultivariateStats.jl, plus a
//! case ported from MultivariateStats.jl (MIT). See docs/tests-ppca.md and
//! THIRD_PARTY_NOTICES.

mod reference_support;

use ndarray::Array2;
use raso::projection::{Pca, Ppca, PpcaModel, PpcaSolver, PpcaStop};
use reference_support::*;
use serde_json::Value;

/// EM run to `tol = 1e-15` stalls or converges within 2.4e-12 (relative) of the
/// closed-form covariance on these inputs.
const EM_TOL: f64 = 1e-9;

fn model(input: &Value) -> Ppca {
    Ppca::new().n_components(count(input, "n_components"))
}

fn tight_em(input: &Value) -> Ppca {
    model(input)
        .solver(PpcaSolver::Em)
        .tol(1e-15)
        .max_iter(200_000)
}

/// Noise variance and model covariance `W W' + noise I`, both rotation free.
fn fit(input: &Value, model: Ppca) -> (f64, Array2<f64>, f64, PpcaModel) {
    let x = matrix(&input["data"]);
    let model = model.fit(x.view()).expect("fit");
    let noise = model.noise_variance();
    let w = model.components();
    let mut covariance = w.t().dot(w);
    covariance.diag_mut().mapv_inplace(|v| v + noise);
    let likelihood = *model
        .log_likelihood_history()
        .as_slice()
        .unwrap()
        .last()
        .unwrap();
    (noise, covariance, likelihood, model)
}

/// `divisor_ratio` rescales a reference estimated with the divisor n - 1.
fn matches(input: &Value, model: Ppca, expected: &Value, divisor_ratio: f64, tol: f64) {
    let (noise, covariance, ..) = fit(input, model);
    let want = real(expected, "noise_variance") * divisor_ratio;
    close("noise variance", noise, want, tol * want);
    let want = matrix(&expected["covariance"]) * divisor_ratio;
    let scale = want.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    for (&a, &e) in covariance.iter().zip(&want) {
        close("model covariance", a, e, tol * scale);
    }
}

fn likelihood_and_mean(input: &Value, model: Ppca) {
    let (.., likelihood, model) = fit(input, model);
    let want = real(&input["maximum_likelihood"], "log_likelihood");
    close("log likelihood", likelihood, want, TOL * want.abs());
    relative(
        "mean",
        &model.mean().to_vec(),
        &numbers(&input["mean"]),
        TOL,
    );
}

fn ratio(input: &Value) -> f64 {
    let n = matrix(&input["data"]).nrows() as f64;
    (n - 1.0) / n
}

/// The optimal reconstruction and the generative mapping of the first rows'
/// posterior means.
fn latent_images(input: &Value) {
    let (.., model) = fit(input, model(input));
    let expected = &input["maximum_likelihood"];
    let want = matrix(&expected["reconstruction"]);
    let x = matrix(&input["data"]);
    let head = x.slice(ndarray::s![..want.nrows(), ..]);
    let z = model.transform(head).unwrap();
    for (name, actual) in [
        ("reconstruction", model.inverse_transform(z.view()).unwrap()),
        (
            "observation_mean",
            model.observation_mean(z.view()).unwrap(),
        ),
    ] {
        let want = matrix(&expected[name]);
        assert_eq!(actual.dim(), want.dim());
        for (&a, &e) in actual.iter().zip(&want) {
            close(name, a, e, TOL * e.abs().max(1.0));
        }
    }
}

macro_rules! golden {
    ($name:ident, $default_em:expr) => {
        mod $name {
            use super::*;
            const INPUT: &str = include_str!(concat!("fixtures/ppca/", stringify!($name), ".json"));
            const JULIA: &str =
                include_str!(concat!("fixtures/ppca/", stringify!($name), ".jl.json"));

            /// `Ppca::new()` defaults (closed form).
            #[test]
            fn defaults_match_the_maximum_likelihood_solution() {
                let input = load(INPUT);
                matches(
                    &input,
                    model(&input),
                    &input["maximum_likelihood"],
                    1.0,
                    TOL,
                );
                likelihood_and_mean(&input, model(&input));
                assert!(fit(&input, model(&input)).3.converged());
            }

            #[test]
            fn defaults_match_sklearn_and_multivariatestats_after_divisor() {
                let input = load(INPUT);
                matches(&input, model(&input), &input["sklearn"], ratio(&input), TOL);
                matches(&input, model(&input), &load(JULIA), ratio(&input), TOL);
            }

            #[test]
            fn em_run_tightly_matches_the_maximum_likelihood_solution() {
                let input = load(INPUT);
                let expected = &input["maximum_likelihood"];
                matches(&input, tight_em(&input), expected, 1.0, EM_TOL);
                likelihood_and_mean(&input, tight_em(&input));
            }

            /// At `tol = 1e-6` and 500 iterations EM says whether it got there.
            #[test]
            fn em_at_default_settings_reports_why_it_stopped() {
                let input = load(INPUT);
                let (.., model) = fit(&input, model(&input).solver(PpcaSolver::Em));
                assert_eq!(model.stop_reason(), $default_em);
            }

            #[test]
            fn latent_images_match_the_closed_form() {
                latent_images(&load(INPUT));
            }

            /// Intended: raso is maximum likelihood (divisor n). MultivariateStats
            /// 0.10.5 `ppcaml`
            /// (<https://github.com/JuliaStats/MultivariateStats.jl/blob/v0.10.5/src/ppca.jl>)
            /// and scikit-learn use n - 1; multiply theirs by (n - 1) / n.
            #[test]
            fn noise_variance_uses_divisor_n() {
                let input = load(INPUT);
                let julia = load(JULIA);
                let (noise, ..) = fit(&input, model(&input));
                let theirs = real(&julia, "noise_variance");
                close("converted", noise, theirs * ratio(&input), TOL * theirs);
                assert!((noise - theirs).abs() > 100.0 * TOL * theirs);
            }
        }
    };
}

golden!(tall, PpcaStop::MaxIter);
golden!(wider, PpcaStop::MaxIter);
golden!(one_factor, PpcaStop::Converged);

/// Eight points, two on each of four axes, whose covariance (divisor n) is
/// `diag(9, 4, 4, 4)`: with two components the second one's variance equals the
/// noise variance.
fn degenerate() -> Array2<f64> {
    Array2::from_shape_fn((8, 4), |(i, j)| {
        let amplitude = if j == 0 { 6.0 } else { 4.0 };
        match (i / 2 == j, i % 2) {
            (false, _) => 0.0,
            (true, 0) => amplitude,
            (true, _) => -amplitude,
        }
    })
}

/// A component with no variance above the noise carries a zero loading, and
/// `inverse_transform` projects onto the remaining one-dimensional span.
#[test]
fn a_component_at_the_noise_level_is_left_out_of_the_reconstruction() {
    let x = degenerate();
    let model = Ppca::new();
    let z = model.fit_transform(x.view()).unwrap();
    let model = model.fit(x.view()).unwrap();
    close("noise", model.noise_variance(), 4.0, 1e-12);
    let w = model.components();
    assert!(w.row(1).iter().all(|&v| v == 0.0), "{w}");
    let rebuilt = model.inverse_transform(z.view()).unwrap();
    let shrunk = model.observation_mean(z.view()).unwrap();
    for ((i, j), &v) in x.indexed_iter() {
        let kept = if j == 0 { v } else { 0.0 };
        close("reconstruction", rebuilt[[i, j]], kept, 1e-12);
        // Tipping & Bishop: W z shrinks that axis by 1 - noise / lambda = 5/9.
        close("observation mean", shrunk[[i, j]], kept * 5.0 / 9.0, 1e-12);
    }
}

/// A random rotation: Gram-Schmidt with every column orthogonalised twice. A
/// single pass leaves `R'R` off the identity by hundreds of rounding units,
/// which gives the rotated data a real, if tiny, excess over the noise.
fn rotation(seed: u64) -> Array2<f64> {
    let mut r = normal(4, 4, seed);
    for j in 0..4 {
        for _ in 0..2 {
            for p in 0..j {
                let earlier = r.column(p).to_owned();
                let overlap = r.column(j).dot(&earlier);
                r.column_mut(j).scaled_add(-overlap, &earlier);
            }
            let norm = r.column(j).dot(&r.column(j)).sqrt();
            r.column_mut(j).mapv_inplace(|v| v / norm);
        }
    }
    let defect = r.t().dot(&r) - Array2::<f64>::eye(4);
    assert!(
        defect.iter().all(|v| v.abs() <= 8.0 * f64::EPSILON),
        "seed {seed} is not orthogonal: {defect}"
    );
    r
}

/// The same data rotated: in exact arithmetic nothing changes. In f64 the
/// second eigenvalue exceeds the noise variance by rounding, which raso treats
/// as no excess.
#[test]
fn a_component_at_the_noise_level_is_left_out_after_rotation() {
    for seed in 1000..3000 {
        let rotation = rotation(seed);
        let x = degenerate().dot(&rotation.t());
        let model = Ppca::new();
        let z = model.fit_transform(x.view()).unwrap();
        let model = model.fit(x.view()).unwrap();
        let back = model.inverse_transform(z.view()).unwrap().dot(&rotation);
        for ((i, j), &v) in degenerate().indexed_iter() {
            let kept = if j == 0 { v } else { 0.0 };
            close(&format!("seed {seed}"), back[[i, j]], kept, 1e-9);
        }
    }
}

/// On the same data EM converges slowly on the component at the noise level: at
/// its default 500 iterations that direction still carries a few percent of the
/// main loading, and `stop_reason` says the cap was reached.
#[test]
fn em_on_a_component_at_the_noise_level_reports_the_iteration_cap() {
    let model = Ppca::new().solver(PpcaSolver::Em);
    let model = model.fit(degenerate().view()).unwrap();
    assert_eq!(model.stop_reason(), PpcaStop::MaxIter);
    assert!(!model.converged());
}

/// Ported from the `ppcaml` block of `@testset "Probabilistic PCA"`
/// (MultivariateStats.jl, MIT):
/// <https://github.com/JuliaStats/MultivariateStats.jl/blob/v0.10.5/test/ppca.jl>.
/// Reconstructing PPCA scores equals reconstructing PCA scores. Upstream runs
/// its closed form too; raso's two are both exact, hence the tight bound.
#[test]
fn multivariatestats_reconstruction_equals_pca_reconstruction() {
    let x = normal(1000, 5, 81) * &ndarray::array![0.7, 0.55, 0.3, 0.22, 0.22];
    let ppca = Ppca::new().n_components(4);
    let z = ppca.fit_transform(x.view()).unwrap();
    let ppca = ppca.fit(x.view()).unwrap();
    let pca = Pca::new().n_components(4);
    let scores = pca.fit_transform(x.view()).unwrap();
    let pca = pca.fit(x.view()).unwrap();
    let a = ppca.inverse_transform(z.view()).unwrap();
    let e = pca.inverse_transform(scores.view()).unwrap();
    for (&a, &e) in a.iter().zip(&e) {
        close("reconstruction", a, e, 1e-10);
    }
}
