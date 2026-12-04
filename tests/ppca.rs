//! Original PPCA tests derived from Tipping & Bishop (1999), equations 4–9.
//! Numerical fixtures and provenance are documented in docs/tests-ppca.md.
use ndarray::{Array2, array, s};
use proptest::prelude::*;
use raso::projection::pca::{Pca, Ppca, PpcaModel, PpcaSolver, PpcaStop};

fn diagonal_fixture() -> Array2<f64> {
    // Eight centered samples have ML covariance diag(9, 4, 1, 1/2).
    let mut x = Array2::zeros((8, 4));
    for (j, variance) in [9.0_f64, 4.0, 1.0, 0.5].into_iter().enumerate() {
        x[[2 * j, j]] = (4.0 * variance).sqrt();
        x[[2 * j + 1, j]] = -(4.0 * variance).sqrt();
    }
    x
}

fn model(k: usize) -> Ppca {
    Ppca::new()
        .n_components(k)
        .max_iter(3000)
        .tol(1e-11)
        .random_state(13)
}

fn em_model(k: usize) -> Ppca {
    model(k).solver(PpcaSolver::Em)
}

fn marginal_covariance(model: &PpcaModel) -> Array2<f64> {
    let w = model.components();
    let mut covariance = w.t().dot(w);
    let noise = model.noise_variance();
    for i in 0..covariance.nrows() {
        covariance[[i, i]] += noise;
    }
    covariance
}

fn close(a: &Array2<f64>, b: &Array2<f64>, tol: f64) {
    assert_eq!(a.dim(), b.dim());
    for ((i, j), value) in a.indexed_iter() {
        assert!(
            (value - b[[i, j]]).abs() <= tol,
            "({i},{j}): {value} != {}",
            b[[i, j]]
        );
    }
}

fn assert_likelihood_ascent(model: &PpcaModel) {
    let history = model.log_likelihood_history().as_slice().unwrap();
    assert!(
        history.len() >= 2,
        "must expose initial and updated likelihoods"
    );
    assert!(history.iter().all(|v| v.is_finite()));
    for pair in history.windows(2) {
        assert!(
            pair[1] >= pair[0] - 1e-8 * (1.0 + pair[0].abs()),
            "likelihood decreased: {pair:?}"
        );
    }
}

#[test]
fn em_matches_closed_form_ml_covariance_and_noise() {
    let x = diagonal_fixture();
    let ppca = em_model(2);
    let ppca = ppca.fit(x.view()).unwrap();
    assert!((ppca.noise_variance() - 0.75).abs() < 2e-4);
    let expected = Array2::from_diag(&array![9.0, 4.0, 0.75, 0.75]);
    close(&marginal_covariance(&ppca), &expected, 2e-3);
    assert_eq!(ppca.components().dim(), (2, 4));
    assert!(ppca.mean().iter().all(|x| x.abs() < 1e-12));
    assert_likelihood_ascent(&ppca);
    let exact =
        -4.0 * (4.0 * (2.0 * std::f64::consts::PI).ln() + (9.0_f64 * 4.0 * 0.75 * 0.75).ln() + 4.0);
    assert!(
        (ppca
            .log_likelihood_history()
            .as_slice()
            .unwrap()
            .last()
            .unwrap()
            - exact)
            .abs()
            < 1e-5
    );
}

#[test]
fn likelihood_improves_from_initialization() {
    let ppca = em_model(2);
    let ppca = ppca.fit(diagonal_fixture().view()).unwrap();
    assert_likelihood_ascent(&ppca);
    let history = ppca.log_likelihood_history().as_slice().unwrap();
    assert!(history.last().unwrap() > &history[0]);
}

#[test]
fn posterior_transform_observation_mean_and_reconstruction_use_loadings() {
    let x = diagonal_fixture();
    let ppca = model(1);
    let z = ppca.fit_transform(x.view()).unwrap();
    let ppca = ppca.fit(x.view()).unwrap();
    let w = ppca.components();
    let mean = ppca.mean();
    let m = w.row(0).dot(&w.row(0)) + ppca.noise_variance();
    for i in 0..x.nrows() {
        let expected = (0..x.ncols())
            .map(|j| (x[[i, j]] - mean[j]) * w[[0, j]])
            .sum::<f64>()
            / m;
        assert!((z[[i, 0]] - expected).abs() < 1e-10);
    }
    let generated = ppca.observation_mean(z.view()).unwrap();
    for ((i, j), value) in generated.indexed_iter() {
        assert!((value - (mean[j] + z[[i, 0]] * w[[0, j]])).abs() < 1e-10);
    }
    // The optimal reconstruction undoes the posterior shrinkage: with one
    // loading w it is the projection of x onto w.
    let reconstructed = ppca.inverse_transform(z.view()).unwrap();
    let norm2 = w.row(0).dot(&w.row(0));
    for i in 0..x.nrows() {
        let along = (0..x.ncols())
            .map(|j| (x[[i, j]] - mean[j]) * w[[0, j]])
            .sum::<f64>()
            / norm2;
        for j in 0..x.ncols() {
            assert!((reconstructed[[i, j]] - (mean[j] + along * w[[0, j]])).abs() < 1e-10);
        }
    }
    close(&z, &ppca.transform(x.view()).unwrap(), 1e-12);
}

#[test]
fn more_latent_dimensions_improve_maximum_likelihood() {
    let x = diagonal_fixture();
    let one = model(1);
    let two = model(2);
    let one = one.fit(x.view()).unwrap();
    let two = two.fit(x.view()).unwrap();
    assert!(
        two.log_likelihood_history()
            .as_slice()
            .unwrap()
            .last()
            .unwrap()
            > one
                .log_likelihood_history()
                .as_slice()
                .unwrap()
                .last()
                .unwrap()
    );
}

#[test]
fn seeded_fit_is_repeatable() {
    let x = diagonal_fixture();
    let a = model(2);
    let b = model(2);
    close(
        &a.fit_transform(x.view()).unwrap(),
        &b.fit_transform(x.view()).unwrap(),
        0.0,
    );
    let a = a.fit(x.view()).unwrap();
    let b = b.fit(x.view()).unwrap();
    assert_eq!(a.noise_variance(), b.noise_variance());
    assert_eq!(
        a.log_likelihood_history().as_slice().unwrap(),
        b.log_likelihood_history().as_slice().unwrap()
    );
}

#[test]
fn translation_and_sample_permutation_preserve_marginal_covariance() {
    let x = diagonal_fixture();
    let shift = array![13.0, -3.0, 7.0, 19.0];
    let mut shifted = x.clone();
    for mut row in shifted.rows_mut() {
        row += &shift;
    }
    shifted.invert_axis(ndarray::Axis(0));
    let a = model(2);
    let b = model(2);
    let a = a.fit(x.view()).unwrap();
    let b = b.fit(shifted.view()).unwrap();
    close(&marginal_covariance(&a), &marginal_covariance(&b), 1e-6);
    for j in 0..4 {
        assert!((b.mean()[j] - shift[j]).abs() < 1e-12);
    }
}

#[test]
fn rotated_reflected_features_transform_covariance_equivariantly() {
    let x = diagonal_fixture();
    let c = 0.6;
    let s = 0.8;
    let rotation = array![
        [c, -s, 0.0, 0.0],
        [s, c, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0]
    ];
    let rotated = x.dot(&rotation);
    let a = model(2);
    let b = model(2);
    let a = a.fit(x.view()).unwrap();
    let b = b.fit(rotated.view()).unwrap();
    let expected = rotation.t().dot(&marginal_covariance(&a)).dot(&rotation);
    close(&marginal_covariance(&b), &expected, 3e-3);
}

#[test]
fn constant_and_rank_deficient_inputs_remain_finite() {
    for x in [
        Array2::from_elem((8, 4), 5.0),
        array![
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 2.0, 3.0, 4.0],
            [2.0, 4.0, 6.0, 8.0],
            [3.0, 6.0, 9.0, 12.0]
        ],
    ] {
        let ppca = model(2);
        let z = ppca.fit_transform(x.view()).unwrap();
        let ppca = ppca.fit(x.view()).unwrap();
        assert!(z.iter().all(|v| v.is_finite()));
        assert!(ppca.components().iter().all(|v| v.is_finite()));
        assert!(ppca.noise_variance().is_finite() && ppca.noise_variance() > 0.0);
        assert!(
            ppca.log_likelihood_history()
                .as_slice()
                .unwrap()
                .iter()
                .all(|v| v.is_finite())
        );
        assert!(
            ppca.inverse_transform(z.view())
                .unwrap()
                .iter()
                .all(|v| v.is_finite())
        );
    }
}

#[test]
fn noncontiguous_views_and_empty_transform_are_supported() {
    let x = diagonal_fixture();
    let mut wide = Array2::zeros((8, 8));
    wide.slice_mut(s![.., ..;2]).assign(&x);
    let a = model(2);
    let b = model(2);
    close(
        &a.fit_transform(x.view()).unwrap(),
        &b.fit_transform(wide.slice(s![.., ..;2])).unwrap(),
        1e-10,
    );
    let a = a.fit(x.view()).unwrap();
    assert_eq!(
        a.transform(Array2::zeros((0, 4)).view()).unwrap().dim(),
        (0, 2)
    );
    assert_eq!(
        a.inverse_transform(Array2::zeros((0, 2)).view())
            .unwrap()
            .dim(),
        (0, 4)
    );
}

#[test]
fn invalid_inputs_and_parameters_are_errors() {
    let x = diagonal_fixture();
    for bad in [
        Array2::zeros((0, 4)),
        Array2::zeros((4, 0)),
        Array2::zeros((1, 4)),
    ] {
        assert!(model(1).fit(bad.view()).is_err());
    }
    for k in [0, 4, 5] {
        assert!(model(k).fit(x.view()).is_err());
    }
    assert!(model(2).fit(Array2::zeros((2, 4)).view()).is_err());
    assert!(model(1).max_iter(0).fit(x.view()).is_err());
    for tol in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(model(1).tol(tol).fit(x.view()).is_err());
    }
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut bad = x.clone();
        bad[[0, 0]] = value;
        assert!(model(1).fit(bad.view()).is_err());
    }
}

#[test]
fn large_constant_feature_offset_does_not_create_spurious_variance() {
    let base = array![
        [-3.0, -0.2, 0.3, 0.0],
        [-2.0, 0.2, -0.1, 0.0],
        [-1.0, -0.2, -0.2, 0.0],
        [0.0, 0.2, 0.3, 0.0],
        [1.0, -0.2, -0.1, 0.0],
        [2.0, 0.2, -0.2, 0.0],
        [3.0, -0.2, 0.0, 0.0],
    ];
    let mut shifted = base.clone();
    shifted.column_mut(3).fill(1e200);
    let reference = model(1);
    let reference_scores = reference.fit_transform(base.view()).unwrap();
    let reference = reference.fit(base.view()).unwrap();
    let translated = model(1);
    let translated_scores = translated.fit_transform(shifted.view()).unwrap();
    let translated = translated.fit(shifted.view()).unwrap();
    assert_eq!(translated.mean()[3], 1e200);
    close(&reference_scores, &translated_scores, 1e-10);
    close(
        &marginal_covariance(&reference),
        &marginal_covariance(&translated),
        1e-10,
    );
    assert!((reference.noise_variance() - translated.noise_variance()).abs() < 1e-12);
    let reconstructed = translated
        .inverse_transform(translated_scores.view())
        .unwrap();
    assert!(reconstructed.column(3).iter().all(|v| *v == 1e200));
}

#[test]
fn representable_variation_survives_large_nonconstant_offset() {
    let base = array![[0.0, -1.0], [2.0, 0.0], [4.0, 1.0]];
    let mut shifted = base.clone();
    shifted.column_mut(0).mapv_inplace(|x| x + 1e16);
    let reference = model(1);
    let translated = model(1);
    let reference_scores = reference.fit_transform(base.view()).unwrap();
    let reference = reference.fit(base.view()).unwrap();
    let translated_scores = translated.fit_transform(shifted.view()).unwrap();
    let translated = translated.fit(shifted.view()).unwrap();
    assert_eq!(translated.mean()[0], 1e16 + 2.0);
    close(&reference_scores, &translated_scores, 1e-8);
    close(
        &marginal_covariance(&reference),
        &marginal_covariance(&translated),
        1e-8,
    );
    assert!((reference.noise_variance() - translated.noise_variance()).abs() < 1e-12);
}

/// Deterministic structured data: `n` rows, three strong directions plus
/// small per-feature variation (no RNG dependency).
fn structured(n: usize, d: usize) -> Array2<f64> {
    Array2::from_shape_fn((n, d), |(i, j)| {
        let t = i as f64;
        let f = j as f64;
        3.0 * (0.7 * t + 0.3).sin() * (0.5 + 0.2 * f).cos()
            + 2.0 * (1.3 * t + 1.1).cos() * (0.4 * f - 0.6).sin()
            + 1.0 * (2.9 * t).sin() * (f * 1.7 + 0.2).cos()
            + 0.3 * (t * 0.37 + f * 2.3).sin() * (t * 1.9 - f).cos()
    })
}

fn max_relative_difference(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    let scale = b.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    a.iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
        / scale
}

#[test]
fn closed_form_is_the_default_and_exact() {
    let x = diagonal_fixture();
    let ppca = Ppca::new().n_components(2);
    let ppca = ppca.fit(x.view()).unwrap();
    assert_eq!(ppca.solver_used(), PpcaSolver::ClosedForm);
    assert_eq!(ppca.stop_reason(), PpcaStop::Converged);
    assert!(ppca.converged());
    assert_eq!(ppca.n_iter(), 0);
    assert!((ppca.noise_variance() - 0.75).abs() < 1e-13);
    let expected = Array2::from_diag(&array![9.0, 4.0, 0.75, 0.75]);
    close(&marginal_covariance(&ppca), &expected, 1e-12);
    let exact =
        -4.0 * (4.0 * (2.0 * std::f64::consts::PI).ln() + (9.0_f64 * 4.0 * 0.75 * 0.75).ln() + 4.0);
    let history = ppca.log_likelihood_history().as_slice().unwrap();
    assert_eq!(history.len(), 1);
    assert!((history[0] - exact).abs() < 1e-12 * exact.abs());
    // Loadings are signed eigenvectors scaled by sqrt(eigenvalue - noise).
    close(
        ppca.components(),
        &array![
            [8.25_f64.sqrt(), 0.0, 0.0, 0.0],
            [0.0, 3.25_f64.sqrt(), 0.0, 0.0]
        ],
        1e-12,
    );
}

#[test]
fn em_tolerance_bounds_parameter_error_against_closed_form() {
    let x = structured(120, 7);
    let exact = Ppca::new().n_components(3);
    let exact = exact.fit(x.view()).unwrap();
    let want = marginal_covariance(&exact);
    for (tol, bound) in [(1e-4, 1e-3), (1e-6, 1e-5), (1e-9, 1e-8)] {
        let em = em_model(3).tol(tol).max_iter(100_000);
        let em = em.fit(x.view()).unwrap();
        assert_eq!(em.stop_reason(), PpcaStop::Converged, "tol {tol}");
        assert_eq!(em.solver_used(), PpcaSolver::Em);
        assert!(em.n_iter() > 1);
        let error = max_relative_difference(&marginal_covariance(&em), &want);
        assert!(error <= bound, "tol {tol}: covariance error {error}");
        assert_likelihood_ascent(&em);
    }
}

#[test]
fn em_below_rounding_tolerance_stalls_near_the_optimum() {
    let x = structured(120, 7);
    let exact = Ppca::new().n_components(3);
    let exact = exact.fit(x.view()).unwrap();
    let em = em_model(3).tol(1e-300).max_iter(1_000_000);
    let em = em.fit(x.view()).unwrap();
    assert_eq!(em.stop_reason(), PpcaStop::Stalled);
    assert!(!em.converged());
    let error = max_relative_difference(&marginal_covariance(&em), &marginal_covariance(&exact));
    assert!(error <= 1e-10, "covariance error {error}");
}

#[test]
fn em_iteration_cap_is_reported() {
    let em = em_model(2).max_iter(2);
    let em = em.fit(structured(50, 6).view()).unwrap();
    assert_eq!(em.stop_reason(), PpcaStop::MaxIter);
    assert!(!em.converged());
    assert_eq!(em.n_iter(), 2);
    assert_eq!(em.log_likelihood_history().as_slice().unwrap().len(), 3);
}

#[test]
fn closed_form_with_fewer_samples_than_features_matches_em() {
    let x = structured(6, 15);
    let exact = Ppca::new().n_components(2);
    let exact = exact.fit(x.view()).unwrap();
    let em = em_model(2).tol(1e-12).max_iter(1_000_000);
    let em = em.fit(x.view()).unwrap();
    let error = max_relative_difference(&marginal_covariance(&em), &marginal_covariance(&exact));
    assert!(error <= 1e-9, "covariance error {error}");
    let em_likelihood = *em
        .log_likelihood_history()
        .as_slice()
        .unwrap()
        .last()
        .unwrap();
    let exact_likelihood = exact.log_likelihood_history().as_slice().unwrap()[0];
    assert!(exact_likelihood >= em_likelihood - 1e-9 * exact_likelihood.abs());
}

#[test]
fn inverse_transform_of_transform_is_the_pca_projection() {
    let x = structured(120, 7);
    let pca = Pca::new().n_components(3);
    let scores = pca.fit_transform(x.view()).unwrap();
    let pca = pca.fit(x.view()).unwrap();
    let want = pca.inverse_transform(scores.view()).unwrap();
    for (solver, tol) in [(PpcaSolver::ClosedForm, 1e-12), (PpcaSolver::Em, 1e-7)] {
        let ppca = model(3).solver(solver).tol(1e-12).max_iter(100_000);
        let z = ppca.fit_transform(x.view()).unwrap();
        let ppca = ppca.fit(x.view()).unwrap();
        let once = ppca.inverse_transform(z.view()).unwrap();
        let error = max_relative_difference(&once, &want);
        assert!(error <= tol, "{solver:?}: reconstruction error {error}");
        // A projection is idempotent; the generative mapping is not.
        let twice = ppca
            .inverse_transform(ppca.transform(once.view()).unwrap().view())
            .unwrap();
        assert!(max_relative_difference(&twice, &once) <= 1e-12);
        let generated = ppca.observation_mean(z.view()).unwrap();
        assert!(max_relative_difference(&generated, &want) > 1e-3);
    }
}

#[test]
fn component_at_noise_level_is_not_recovered() {
    // Covariance diag(9, 1, 1, 1): with two components the noise variance is
    // 1, the second eigenvalue does not exceed it, and its loading is zero.
    let mut x = Array2::zeros((8, 4));
    for (j, variance) in [9.0_f64, 1.0, 1.0, 1.0].into_iter().enumerate() {
        x[[2 * j, j]] = (4.0 * variance).sqrt();
        x[[2 * j + 1, j]] = -(4.0 * variance).sqrt();
    }
    let ppca = model(2);
    let z = ppca.fit_transform(x.view()).unwrap();
    let ppca = ppca.fit(x.view()).unwrap();
    assert!((ppca.noise_variance() - 1.0).abs() < 1e-14);
    let w = ppca.components();
    assert!(w.row(1).iter().all(|v| *v == 0.0));
    assert!(z.column(1).iter().all(|v| *v == 0.0));
    // The round trip is the projection onto the one recoverable axis.
    let mut want = Array2::zeros(x.dim());
    want.column_mut(0).assign(&x.column(0));
    close(&ppca.inverse_transform(z.view()).unwrap(), &want, 1e-12);
    // An arbitrary latent value along the absent direction is ignored.
    let probe = array![[1.0, 5.0]];
    let reconstructed = ppca.inverse_transform(probe.view()).unwrap();
    close(
        &reconstructed,
        &ppca.inverse_transform(array![[1.0, 0.0]].view()).unwrap(),
        0.0,
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(12))]
    #[test]
    fn finite_models_reconstruct_no_worse_than_mean(
        values in prop::collection::vec(-5.0f64..5.0, 32),
        seed in any::<u64>(),
    ) {
        let x = Array2::from_shape_vec((8,4),values).unwrap();
        for solver in [PpcaSolver::ClosedForm, PpcaSolver::Em] {
            let ppca = Ppca::new().n_components(2).max_iter(100).tol(1e-7).random_state(seed).solver(solver);
            let z = ppca.fit_transform(x.view()).unwrap();
            let ppca = ppca.fit(x.view()).unwrap();
            let reconstructed = ppca.inverse_transform(z.view()).unwrap();
            let baseline = x.indexed_iter().map(|((_,j),v)| (v-ppca.mean()[j]).powi(2)).sum::<f64>();
            let error = x.iter().zip(reconstructed.iter()).map(|(a,b)|(a-b).powi(2)).sum::<f64>();
            prop_assert!(error <= baseline + 1e-7*(1.0+baseline));
            prop_assert!(z.iter().all(|v|v.is_finite()));
            prop_assert!(ppca.noise_variance()>0.0);
            prop_assert_eq!(ppca.solver_used(), solver);
            if solver == PpcaSolver::Em {
                assert_likelihood_ascent(&ppca);
            } else {
                prop_assert_eq!(ppca.log_likelihood_history().as_slice().unwrap().len(), 1);
            }
        }
    }
}

#[test]
fn transform_requires_correct_finite_dimensions() {
    let x = diagonal_fixture();
    let ppca = model(2).fit(x.view()).unwrap();
    assert!(ppca.transform(Array2::zeros((3, 5)).view()).is_err());
    assert!(
        ppca.inverse_transform(Array2::zeros((3, 1)).view())
            .is_err()
    );
    assert!(
        ppca.transform(Array2::from_elem((3, 4), f64::NAN).view())
            .is_err()
    );
    assert!(
        ppca.inverse_transform(Array2::from_elem((3, 2), f64::INFINITY).view())
            .is_err()
    );
}

#[test]
fn observation_mean_is_the_generative_mapping() {
    let x = structured(60, 6);
    for solver in [PpcaSolver::ClosedForm, PpcaSolver::Em] {
        let params = model(2).solver(solver);
        let z = params.fit_transform(x.view()).unwrap();
        let ppca = params.fit(x.view()).unwrap();
        let w = ppca.components();
        let mut want = z.dot(w);
        for mut row in want.rows_mut() {
            row += ppca.mean();
        }
        close(&ppca.observation_mean(z.view()).unwrap(), &want, 0.0);
    }
    let ppca = model(2).fit(x.view()).unwrap();
    assert!(ppca.observation_mean(Array2::zeros((1, 3)).view()).is_err());
    assert!(
        ppca.observation_mean(Array2::from_elem((1, 2), f64::NAN).view())
            .is_err()
    );
}
