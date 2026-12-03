//! Reference tests for t-SNE: exact joint probabilities from scikit-learn and
//! openTSNE, embedding quality against scikit-learn's exact method, and cases
//! ported from scikit-learn and openTSNE (both BSD-3-Clause). See
//! docs/tests-tsne.md and THIRD_PARTY_NOTICES.

mod reference_support;

use ndarray::{Array2, Axis, array};
use raso::projection::Tsne;
use raso::projection::tsne::{DistanceMetric, TsneError, joint_probabilities};
use reference_support::quality::{check_measures, measure, within_margin};
use reference_support::*;
use serde_json::Value;
use std::sync::OnceLock;

/// raso bisects each bandwidth to 1e-8 in entropy (200 steps at most), openTSNE
/// 1.0.4 to 1e-8 as well, scikit-learn 1.9.1 to 1e-5
/// (<https://github.com/scikit-learn/scikit-learn/blob/1.9.1/sklearn/manifold/_utils.pyx>).
/// The absolute floor covers the different clamping of vanishing entries.
const P_ATOL: f64 = 1e-10;
/// Against the fixtures' independent solution, bisected far past any library's
/// stop. Measured worst: 9.8e-9 of the largest probability, 4.5e-9 entrywise.
const CONVERGED_TOL: f64 = 1e-7;
/// Against openTSNE, which stops as raso does. Measured worst: 1.6e-8 of the
/// largest probability, 6.7e-8 entrywise.
const OPENTSNE_TOL: f64 = 1e-6;
/// Against scikit-learn. These bounds describe scikit-learn, not raso's
/// accuracy: the whole difference is its own distance from the converged
/// solution under its 1e-5 stop (measured worst 1.1e-3 entrywise, 1.1e-5 of the
/// largest probability), while raso is held to [`CONVERGED_TOL`] against that
/// solution on every run.
const SKLEARN_LARGEST_TOL: f64 = 2e-5;
const SKLEARN_ENTRY_TOL: f64 = 2e-3;

fn metric(name: &str) -> DistanceMetric {
    match name {
        "euclidean" => DistanceMetric::Euclidean,
        "manhattan" => DistanceMetric::Manhattan,
        "cosine" => DistanceMetric::Cosine,
        other => panic!("unknown metric {other}"),
    }
}

/// Runs where the reference library itself is far from the converged solution.
/// Each is asserted by [`reference_is_off`] in the two tests below instead of
/// being compared with raso.
const REFERENCE_FAULTS: [(&str, &str, f64); 4] = [
    ("duplicates_euclidean", "sklearn", 3.0),
    ("gaussian_euclidean", "opentsne", 2.0),
    ("gaussian_manhattan", "opentsne", 2.0),
    ("gaussian_cosine", "opentsne", 2.0),
];

/// Every run of a fixture: perplexity, raso's upper triangle and the library's.
fn runs(fixture: &str, library: &str) -> Vec<(f64, Vec<f64>, Vec<f64>)> {
    let fixture = load(fixture);
    let x = matrix(&fixture["data"]);
    let n = x.nrows();
    let all: Vec<_> = fixture["runs"]
        .as_array()
        .expect("runs")
        .iter()
        .map(|run| {
            let perplexity = real(run, "perplexity");
            let p = joint_probabilities(x.view(), perplexity, metric(text(&fixture, "metric")));
            assert_eq!(p, p.t(), "symmetry");
            assert!(p.diag().iter().all(|&v| v == 0.0), "diagonal");
            let upper: Vec<f64> = (0..n)
                .flat_map(|i| (i + 1..n).map(move |j| (i, j)))
                .map(|(i, j)| p[[i, j]])
                .collect();
            let expected = numbers(&run[library]);
            assert_eq!(upper.len(), expected.len());
            (perplexity, upper, expected)
        })
        .collect();
    assert!(!all.is_empty(), "no runs");
    all
}

/// Every entry within `of_largest` of the largest probability and within
/// `entrywise` of itself, for all runs but the library's known faults.
fn compare(name: &str, fixture: &str, library: &str, of_largest: f64, entrywise: f64) {
    for (perplexity, ours, expected) in runs(fixture, library) {
        if REFERENCE_FAULTS.contains(&(name, library, perplexity)) {
            continue;
        }
        let largest = expected.iter().copied().fold(0.0, f64::max);
        for (&a, &e) in ours.iter().zip(&expected) {
            let label = format!("{library}, perplexity {perplexity}");
            close(&label, a, e, of_largest * largest);
            close(&label, a, e, P_ATOL + entrywise * e.abs().max(P_ATOL));
        }
    }
}

macro_rules! affinities {
    ($name:ident) => {
        mod $name {
            use super::*;
            pub const F: &str = include_str!(concat!("fixtures/tsne/", stringify!($name), ".json"));
            const NAME: &str = stringify!($name);
            #[test]
            fn joint_probabilities_match_the_converged_solution() {
                compare(NAME, F, "converged", CONVERGED_TOL, CONVERGED_TOL);
            }
            #[test]
            fn joint_probabilities_match_sklearn() {
                compare(NAME, F, "sklearn", SKLEARN_LARGEST_TOL, SKLEARN_ENTRY_TOL);
            }
            #[test]
            fn joint_probabilities_match_opentsne() {
                compare(NAME, F, "opentsne", OPENTSNE_TOL, OPENTSNE_TOL);
            }
        }
    };
}

affinities!(gaussian_euclidean);
affinities!(gaussian_manhattan);
affinities!(gaussian_cosine);
affinities!(large_scale_euclidean);
affinities!(duplicates_euclidean);

/// raso matches the converged solution at this perplexity, while the reference
/// is more than 1e-2 of the largest probability away from it.
fn reference_is_off(fixture: &str, library: &str, perplexity: f64) {
    let find = |key: &str| {
        runs(fixture, key)
            .into_iter()
            .find(|run| run.0 == perplexity)
            .expect("perplexity is in the fixture")
    };
    let (_, ours, truth) = find("converged");
    let (_, _, theirs) = find(library);
    let largest = truth.iter().copied().fold(0.0, f64::max);
    for (&a, &e) in ours.iter().zip(&truth) {
        close("converged", a, e, CONVERGED_TOL * largest);
    }
    let gap = theirs
        .iter()
        .zip(&truth)
        .map(|(a, e)| (a - e).abs())
        .fold(0.0, f64::max);
    assert!(gap > 1e-2 * largest, "{library} gap {gap:e}");
}

/// The reference is off, not raso: nine of the twenty rows cannot reach
/// perplexity 3 (eight coincident rows, and one whose nearest neighbours are all
/// eight of them), and scikit-learn 1.9.1 `_binary_search_perplexity`
/// (<https://github.com/scikit-learn/scikit-learn/blob/1.9.1/sklearn/manifold/_utils.pyx>)
/// ends 8% of the largest probability from the converged solution. Its values
/// stay in the fixture; no conversion applies.
#[test]
fn sklearn_is_off_for_the_unattainable_perplexity_on_duplicates() {
    reference_is_off(duplicates_euclidean::F, "sklearn", 3.0);
}

/// The reference is off, not raso: at perplexity 2 openTSNE 1.0.4
/// `compute_gaussian_perplexity`
/// (<https://github.com/pavlin-policar/openTSNE/blob/v1.0.4/openTSNE/_tsne.pyx>)
/// is 2% to 14% of the largest probability from the converged solution on all
/// three inputs.
#[test]
fn opentsne_is_off_at_perplexity_2() {
    for f in [
        gaussian_euclidean::F,
        gaussian_manhattan::F,
        gaussian_cosine::F,
    ] {
        reference_is_off(f, "opentsne", 2.0);
    }
}

/// Intended: the shared cosine convention puts zero vectors at distance 0 from
/// each other and 1 from any other vector.
#[test]
fn cosine_zero_vectors_are_mutual_neighbors() {
    let x = Array2::from_shape_fn((8, 2), |(i, j)| if i < 4 { 0.0 } else { 1.0 + j as f64 });
    let p = joint_probabilities(x.view(), 3.0, DistanceMetric::Cosine);
    assert!(p[[0, 1]] > 100.0 * p[[0, 4]]);
    assert!(p[[4, 5]] > 100.0 * p[[0, 4]]);
}

// --------------------------------------------------------- embedding quality

struct Fits {
    trustworthiness: Vec<f64>,
    preservation: Vec<f64>,
    kl: Vec<f64>,
}

/// Ten seeded raso fits at the fixture's settings.
fn fits(fixture: &Value) -> Fits {
    let x = matrix(&fixture["data"]);
    let one = |seed: u64| {
        let mut model = Tsne::new()
            .perplexity(real(fixture, "perplexity"))
            .learning_rate(real(fixture, "learning_rate"))
            .n_iter(count(fixture, "iterations"))
            .random_state(seed);
        let y = model.fit_transform(x.view()).expect("fit");
        let m = measure(&x, &y, count(fixture, "neighbors"));
        (
            m.trustworthiness,
            m.preservation,
            model.kl_divergence().unwrap(),
        )
    };
    let results: Vec<_> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..10).map(|seed| scope.spawn(move || one(seed))).collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("fit thread"))
            .collect()
    });
    Fits {
        trustworthiness: results.iter().map(|r| r.0).collect(),
        preservation: results.iter().map(|r| r.1).collect(),
        kl: results.iter().map(|r| r.2).collect(),
    }
}

macro_rules! quality {
    ($name:ident $(, trust #[$t:meta])? $(, keep #[$p:meta])? $(, kl #[$k:meta])?) => {
        mod $name {
            use super::*;
            const F: &str = include_str!(concat!("fixtures/quality/", stringify!($name), ".json"));

            fn shared() -> &'static (Value, Fits) {
                static CACHE: OnceLock<(Value, Fits)> = OnceLock::new();
                CACHE.get_or_init(|| {
                    let fixture = load(F);
                    let fits = fits(&fixture);
                    (fixture, fits)
                })
            }

            #[test]
            fn measures_reproduce_the_reference() {
                check_measures(&load(F));
            }

            #[test]
            $(#[$t])?
            fn trustworthiness_is_within_the_reference_spread() {
                let (f, ours) = shared();
                within_margin("trustworthiness", &ours.trustworthiness, &f["reference"]["trustworthiness"]);
            }

            #[test]
            $(#[$p])?
            fn neighbor_preservation_is_within_the_reference_spread() {
                let (f, ours) = shared();
                within_margin("preservation", &ours.preservation, &f["reference"]["preservation"]);
            }

            #[test]
            $(#[$k])?
            fn kl_divergence_is_within_the_reference_spread() {
                let (f, ours) = shared();
                within_margin("KL divergence", &ours.kl, &f["reference"]["kl_divergence"]);
            }
        }
    };
}

quality!(tsne_blobs);
quality!(tsne_s_curve);
quality!(tsne_nested);

// ---------------------------------------------------------------- ported cases
// scikit-learn: https://github.com/scikit-learn/scikit-learn/blob/1.9.1/sklearn/manifold/tests/test_t_sne.py
// openTSNE: https://github.com/pavlin-policar/openTSNE/tree/v1.0.4/tests

fn finite(y: &Array2<f64>) -> bool {
    y.iter().all(|v| v.is_finite())
}

/// `test_preserve_trustworthiness_approximately`, exact method, random start.
/// `learning_rate="auto"` resolves to 50 here.
#[test]
fn sklearn_trustworthiness_is_preserved_approximately() {
    let x = normal(50, 2, 101);
    let y = Tsne::new()
        .learning_rate(50.0)
        .n_iter(700)
        .random_state(0)
        .fit_transform(x.view())
        .unwrap();
    assert!(measure(&x, &y, 1).trustworthiness > 0.85);
}

/// `test_optimization_minimizes_kl_divergence`, on upstream's blobs. Upstream
/// compares the KL divergence after 250, 300 and 350 iterations, but at 250
/// scikit-learn 1.9.1 reports `np.finfo(float).max` (1.797e308), the value
/// `_gradient_descent` starts `error` with (the fixture keeps all three values),
/// so "300 is no worse than 250" cannot fail there. Only "350 is no worse than
/// 300" is effectively asserted, and only that is asserted here. (Upstream runs
/// its default Barnes-Hut method; raso is exact.) With raso's 250-iteration
/// exaggeration it holds, though raso's value does rise from 250 to 300. It fails
/// under the `n_iter / 4` schedule of raso 0.3.
#[test]
fn sklearn_more_iterations_lower_the_kl_divergence() {
    let input = load(include_str!("fixtures/tsne/sklearn_blobs_input.json"));
    assert_eq!(real(&input["sklearn_kl_divergence"], "250"), f64::MAX);
    let x = matrix(&input["data"]);
    let kl: Vec<f64> = [300, 350]
        .into_iter()
        .map(|iterations| {
            let mut model = Tsne::new()
                .perplexity(10.0)
                .learning_rate(100.0)
                .n_iter(iterations)
                .random_state(0);
            model.fit_transform(x.view()).unwrap();
            model.kl_divergence().unwrap()
        })
        .collect();
    assert!(kl[1] <= kl[0], "KL after 300 and 350 iterations: {kl:?}");
}

/// Intended: raso carries velocity and gains across the end of early
/// exaggeration, as van der Maaten's `tsne.py` and `tsne_p.m`
/// (<https://lvdmaaten.github.io/tsne/>) and `bhtsne`
/// (<https://github.com/lvdmaaten/bhtsne/blob/cd619e6c186b909a2d8ed26fbf0b1afec770f43d/tsne.cpp>)
/// do in their single loop, and openTSNE 1.0.4 does by keeping `update` and
/// `gains` on the optimiser across its two `optimize` calls
/// (<https://github.com/pavlin-policar/openTSNE/blob/v1.0.4/openTSNE/tsne.py>).
/// scikit-learn 1.9.1 alone resets them: both are initialised inside
/// `_gradient_descent`, which `_tsne` calls twice
/// (<https://github.com/scikit-learn/scikit-learn/blob/1.9.1/sklearn/manifold/_t_sne.py>).
/// There is no setting that converts one into the other.
///
/// With 250 exaggerated iterations, iteration 251 starting from rest would move
/// each coordinate by `-learning_rate * gain * gradient` with gain 0.8 or 1.2
/// (before recentring). raso's step must be something else.
#[test]
fn velocity_and_gains_carry_across_the_end_of_early_exaggeration() {
    let x = matrix(&load(include_str!("fixtures/tsne/sklearn_blobs_input.json"))["data"]);
    let rate = 100.0;
    let after = |iterations: usize| {
        Tsne::new()
            .perplexity(10.0)
            .learning_rate(rate)
            .n_iter(iterations)
            .random_state(0)
            .fit_transform(x.view())
            .unwrap()
    };
    let (before, next) = (after(250), after(251));
    let n = x.nrows();
    let p = joint_probabilities(x.view(), 10.0, DistanceMetric::Euclidean);
    let kernel = Array2::from_shape_fn((n, n), |(i, j)| {
        let d = &before.row(i) - &before.row(j);
        if i == j { 0.0 } else { 1.0 / (1.0 + d.dot(&d)) }
    });
    let total = kernel.sum();
    let gradient = Array2::from_shape_fn((n, 2), |(i, c)| {
        (0..n)
            .map(|j| {
                4.0 * (p[[i, j]] - kernel[[i, j]] / total)
                    * kernel[[i, j]]
                    * (before[[i, c]] - before[[j, c]])
            })
            .sum::<f64>()
    });
    let mut from_rest = &before - &gradient.mapv(|g| rate * g * if g > 0.0 { 1.2 } else { 0.8 });
    let mean = from_rest.mean_axis(ndarray::Axis(0)).unwrap();
    from_rest -= &mean;
    let largest = |a: &Array2<f64>| a.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let difference = largest(&(&next - &from_rest));
    let step = largest(&(&from_rest - &before));
    assert!(
        difference > 0.1 * step,
        "iteration 251 looks like a restart: differs by {difference:e} on a step of {step:e}"
    );
}

/// `test_early_exaggeration_used`.
#[test]
fn sklearn_early_exaggeration_has_an_effect() {
    let x = normal(25, 2, 102);
    let run = |exaggeration| {
        Tsne::new()
            .perplexity(1.0)
            .learning_rate(100.0)
            .n_iter(250)
            .early_exaggeration(exaggeration)
            .random_state(0)
            .fit_transform(x.view())
            .unwrap()
    };
    let (a, b) = (run(1.0), run(10.0));
    assert!(
        a.iter()
            .zip(&b)
            .any(|(a, b)| (a - b).abs() > 1e-8 + 1e-5 * b.abs())
    );
}

/// `test_reduction_to_one_component`.
#[test]
fn sklearn_reduction_to_one_component() {
    let y = Tsne::new()
        .n_components(1)
        .perplexity(4.0)
        .fit_transform(normal(5, 2, 103).view())
        .unwrap();
    assert!(finite(&y));
}

/// `test_kl_divergence_not_nan`, exact method.
#[test]
fn sklearn_kl_divergence_is_reported_at_any_iteration_count() {
    let mut model = Tsne::new()
        .perplexity(2.0)
        .learning_rate(100.0)
        .n_iter(503)
        .random_state(0);
    model.fit_transform(normal(50, 2, 104).view()).unwrap();
    assert!(!model.kl_divergence().unwrap().is_nan());
}

/// `test_accessible_kl_divergence`: the reported value is the divergence of the
/// returned embedding, recomputed here from the public affinities.
#[test]
fn sklearn_reported_kl_divergence_matches_the_embedding() {
    let x = normal(50, 2, 105);
    let mut model = Tsne::new().n_iter(500).random_state(0);
    let y = model.fit_transform(x.view()).unwrap();
    let p = joint_probabilities(x.view(), 30.0, DistanceMetric::Euclidean);
    let kernel = Array2::from_shape_fn((50, 50), |(i, j)| {
        let d = &y.row(i) - &y.row(j);
        if i == j { 0.0 } else { 1.0 / (1.0 + d.dot(&d)) }
    });
    let total = kernel.sum();
    let kl: f64 = p
        .iter()
        .zip(&kernel)
        .filter(|&(&p, _)| p > 0.0)
        .map(|(&p, &k)| p * (p / (k / total).max(1e-12)).ln())
        .sum();
    close("KL divergence", model.kl_divergence().unwrap(), kl, 1.5e-5);
}

/// `test_uniform_grid`, exact method (lines 869-905 at 1.9.1). When a seed fails
/// the assertion, upstream sets `init` to the final embedding, reruns (early
/// exaggeration included) and asserts again, to allow for a bad local minimum.
/// The rerun is ported with [`Tsne::initial_embedding`].
#[test]
fn sklearn_uniform_grid_stays_uniform() {
    let grid = Array2::from_shape_fn((100, 2), |(i, j)| {
        if j == 0 {
            (i / 10) as f64
        } else {
            (i % 10) as f64
        }
    });
    for seed in 0..3 {
        let model = || {
            Tsne::new()
                .perplexity(50.0)
                .learning_rate(50.0)
                .n_iter(500)
                .random_state(seed)
        };
        let first = model().fit_transform(grid.view()).unwrap();
        if let Err(problem) = uniform_grid(&first) {
            let rerun = model()
                .initial_embedding(first)
                .fit_transform(grid.view())
                .unwrap();
            if let Err(again) = uniform_grid(&rerun) {
                panic!("seed {seed}: {problem}; after the rerun: {again}");
            }
        }
    }
}

/// Upstream's `assert_uniform_grid`: nearest-neighbour distances are positive
/// and roughly equal.
fn uniform_grid(y: &Array2<f64>) -> Result<(), String> {
    let n = y.nrows();
    let nearest: Vec<f64> = (0..n)
        .map(|i| {
            (0..n)
                .filter(|&j| j != i)
                .map(|j| {
                    let d = &y.row(i) - &y.row(j);
                    d.dot(&d).sqrt()
                })
                .fold(f64::INFINITY, f64::min)
        })
        .collect();
    let mean = nearest.iter().sum::<f64>() / n as f64;
    let least = nearest.iter().copied().fold(f64::INFINITY, f64::min);
    let most = nearest.iter().copied().fold(0.0, f64::max);
    if least > 0.1 && least / mean > 0.5 && most / mean < 2.0 {
        Ok(())
    } else {
        Err(format!(
            "closest pair {least}, mean {mean}, farthest {most}"
        ))
    }
}

/// `test_tsne_perplexity_validation`: perplexity must be below the sample count.
#[test]
fn sklearn_perplexity_at_or_above_n_is_rejected() {
    let x = normal(20, 2, 106);
    for perplexity in [20.0, 50.0] {
        assert!(
            Tsne::new()
                .perplexity(perplexity)
                .fit_transform(x.view())
                .is_err()
        );
    }
}

/// openTSNE `test_that_regular_matrix_sums_to_one`, on data of iris's shape.
#[test]
fn opentsne_affinities_sum_to_one() {
    let p = joint_probabilities(normal(150, 4, 107).view(), 30.0, DistanceMetric::Euclidean);
    close("sum", p.sum(), 1.0, 1e-7);
}

/// openTSNE `test_early_exaggeration_does_not_collapse`, with default settings.
/// Upstream asserts only that some coordinate exceeds 1e-8 in magnitude, which
/// raso's random start (standard deviation 1e-4) already satisfies. Added: every
/// embedding axis ends with a standard deviation above 1, so a run that stayed
/// near the start fails.
#[test]
fn opentsne_default_fits_do_not_collapse() {
    for n in [100, 150, 200] {
        for d in [5, 10, 20] {
            let x = normal(n, d, 108);
            let y = Tsne::new()
                .random_state(42)
                .fit_transform(x.view())
                .unwrap();
            assert!(y.iter().any(|v| v.abs() > 1e-8));
            let spread = y.std_axis(Axis(0), 0.0);
            assert!(spread.iter().all(|&s| s > 1.0), "n={n} d={d}: {spread}");
        }
    }
}

/// Coincident rows must still give finite output (openTSNE's duplicated-rows
/// case, at a size the exact method handles).
#[test]
fn opentsne_heavily_duplicated_rows_work() {
    let rows = array![[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]];
    let x = Array2::from_shape_fn((90, 2), |(i, j)| rows[[i % 3, j]]);
    let y = Tsne::new()
        .early_exaggeration(100.0)
        .random_state(0)
        .fit_transform(x.view())
        .unwrap();
    assert!(finite(&y));
}

// ----------------------------------------------- extreme supplied embeddings

/// Three points started at `-s`, 0 and `s` on a line, left there (the gradient
/// is negligible at these distances).
fn from_extreme_start(s: f64, iterations: usize) -> Result<f64, TsneError> {
    let mut model = Tsne::new()
        .n_components(1)
        .perplexity(2.0)
        .n_iter(iterations)
        .early_exaggeration_iter(0)
        .initial_embedding(array![[-s], [0.0], [s]]);
    model.fit_transform(array![[0.0], [1.0], [2.0]].view())?;
    Ok(model.kl_divergence().expect("fitted"))
}

/// The divergence at any large `s`: the Student-t weights are then in the ratios
/// 1 : 1/4 : 1 of inverse squared distance.
fn divergence_at_large_scale() -> f64 {
    let x = array![[0.0], [1.0], [2.0]];
    let p = joint_probabilities(x.view(), 2.0, DistanceMetric::Euclidean);
    [(0, 1, 1.0), (0, 2, 0.25), (1, 2, 1.0)]
        .into_iter()
        .map(|(i, j, weight)| 2.0 * p[[i, j]] * (p[[i, j]] / (weight / 4.5)).ln())
        .sum()
}

#[test]
fn a_very_large_supplied_start_gives_the_exact_divergence() {
    for iterations in [0, 1] {
        let kl = from_extreme_start(1e100, iterations).expect("representable");
        close("KL", kl, divergence_at_large_scale(), 1e-9);
    }
}

/// Where squared distances overflow, an overflow error is acceptable; another
/// finite number is not.
#[test]
#[ignore = "divergence: at s = 1e200 the fit succeeds with KL 25.84 instead of 0.174 or an error, with 0 and 1 iterations"]
fn an_overflowing_supplied_start_is_an_error_or_still_exact() {
    for iterations in [0, 1] {
        match from_extreme_start(1e200, iterations) {
            Err(error) => assert_eq!(error, TsneError::NumericalOverflow),
            Ok(kl) => close("KL", kl, divergence_at_large_scale(), 1e-9),
        }
    }
}
