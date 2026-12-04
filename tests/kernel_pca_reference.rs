//! Reference tests for kernel PCA: golden fixtures from scikit-learn and
//! MultivariateStats.jl, plus cases ported from scikit-learn (BSD-3-Clause).
//! See docs/tests-svd-kernel.md and THIRD_PARTY_NOTICES.

mod reference_support;

use ndarray::{Array2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, Uniform};
use raso::projection::{Kernel, KernelPca};
use reference_support::*;
use serde_json::Value;

fn kernel(input: &Value) -> Kernel {
    match text(input, "kernel") {
        "rbf" => Kernel::Rbf {
            gamma: real(input, "gamma"),
        },
        "poly" => Kernel::Polynomial {
            gamma: real(input, "gamma"),
            degree: count(input, "degree") as u32,
            coef0: real(input, "coef0"),
        },
        "cosine" => Kernel::Cosine,
        other => panic!("unknown kernel {other}"),
    }
}

fn golden(input: &str, reference: &str, tol: f64) {
    let (input, reference) = (load(input), load(reference));
    let model = KernelPca::new()
        .kernel(kernel(&input))
        .n_components(count(&input, "n_components"));
    let train = model
        .fit_transform(matrix(&input["train"]).view())
        .expect("fit");
    let model = model.fit(matrix(&input["train"]).view()).expect("fit");
    let test = model
        .transform(matrix(&input["test"]).view())
        .expect("transform");
    let expected = numbers(&reference["eigenvalues"]);
    relative("eigenvalue", &model.eigenvalues().to_vec(), &expected, tol);
    // Training and held-out rows together: each component has one sign for both,
    // and one scale.
    let both = |a: &Array2<f64>, b: &Array2<f64>| {
        ndarray::concatenate(ndarray::Axis(0), &[a.view(), b.view()]).expect("same columns")
    };
    columns_up_to_sign(
        "score",
        &both(&train, &test),
        &both(
            &matrix(&reference["train_scores"]),
            &matrix(&reference["test_scores"]),
        ),
        tol,
        None,
    );
}

macro_rules! golden {
    ($name:ident, $tol:expr) => {
        mod $name {
            use super::*;
            const INPUT: &str =
                include_str!(concat!("fixtures/kernel_pca/", stringify!($name), ".json"));
            #[test]
            fn matches_sklearn() {
                golden(INPUT, INPUT, $tol);
            }
            #[test]
            fn matches_multivariatestats() {
                golden(
                    INPUT,
                    include_str!(concat!(
                        "fixtures/kernel_pca/",
                        stringify!($name),
                        ".jl.json"
                    )),
                    $tol,
                );
            }
        }
    };
}

golden!(rbf, TOL);
golden!(rbf_flat, TOL);
golden!(poly2, TOL);
golden!(poly3, TOL);
golden!(cosine, TOL);

// ---------------------------------------------------------------- ported cases
// https://github.com/scikit-learn/scikit-learn/blob/1.9.1/sklearn/decomposition/tests/test_kernel_pca.py
// (BSD-3-Clause)

fn uniform(rows: usize, cols: usize, seed: u64) -> Array2<f64> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let d = Uniform::new(0.0, 1.0).unwrap();
    Array2::from_shape_simple_fn((rows, cols), || d.sample(&mut rng))
}

/// scikit-learn's `kernel="linear"`.
const LINEAR: Kernel = Kernel::Polynomial {
    gamma: 1.0,
    degree: 1,
    coef0: 0.0,
};

/// Entries within `atol`, each column free to differ by one overall sign.
/// (Upstream compares magnitudes element by element, which also passes a sign
/// flipped on single rows.)
fn columns_close(a: &Array2<f64>, e: &Array2<f64>, atol: f64) {
    columns_up_to_sign("score", a, e, atol, Some(1.0));
}

/// `test_kernel_pca`: raso's kernels, without inverse transform.
#[test]
fn sklearn_fit_transform_agrees_with_fit_then_transform() {
    let (x, held_out) = (uniform(5, 4, 61), uniform(2, 4, 62));
    for k in [
        LINEAR,
        Kernel::Rbf { gamma: 0.25 },
        Kernel::Polynomial {
            gamma: 0.25,
            degree: 3,
            coef0: 1.0,
        },
    ] {
        let params = KernelPca::new().kernel(k).n_components(4);
        let first = params.fit_transform(x.view()).unwrap();
        let model = params.fit(x.view()).unwrap();
        let second = model.transform(x.view()).unwrap();
        columns_close(&first, &second, 1.5e-6);
        assert_eq!(model.transform(held_out.view()).unwrap().dim(), (2, 4));
    }
}

#[test]
fn sklearn_repeated_fits_give_identical_output() {
    let x = uniform(10, 10, 63);
    let first = KernelPca::new().fit_transform(x.view()).unwrap();
    for _ in 0..20 {
        assert_eq!(KernelPca::new().fit_transform(x.view()).unwrap(), first);
    }
}

/// `test_kernel_pca_linear_kernel`.
#[test]
fn sklearn_linear_kernel_is_pca() {
    for features in [4, 10] {
        let (x, held_out) = (uniform(5, features, 64), uniform(2, features, 65));
        let kpca = KernelPca::new().kernel(LINEAR).n_components(4);
        let kpca = kpca.fit(x.view()).unwrap();
        let pca = raso::projection::Pca::new().n_components(4);
        let pca = pca.fit(x.view()).unwrap();
        columns_close(
            &kpca.transform(held_out.view()).unwrap(),
            &pca.transform(held_out.view()).unwrap(),
            1.5e-6,
        );
    }
}

#[test]
fn sklearn_component_count_shapes_the_projection() {
    let (x, held_out) = (uniform(5, 4, 66), uniform(2, 4, 67));
    for k in [1, 2, 4] {
        let model = KernelPca::new().n_components(k);
        let model = model.fit(x.view()).unwrap();
        assert_eq!(model.transform(held_out.view()).unwrap().dim(), (2, k));
    }
}

/// `test_leave_zero_eig`.
#[test]
fn sklearn_null_modes_project_consistently() {
    let x = array![[1.0, 1.0], [0.0, 0.0]];
    let model = KernelPca::new().n_components(2);
    let together = model.fit_transform(x.view()).unwrap();
    let model = model.fit(x.view()).unwrap();
    let separate = model.transform(x.view()).unwrap();
    assert!(separate.iter().all(|v| v.is_finite()));
    columns_close(&separate, &together, 1.5e-6);
}

/// `test_kernel_conditioning`: a tiny eigenvalue is reported as exactly zero.
#[test]
fn sklearn_ill_conditioned_linear_kernel_clips_to_zero() {
    let x = array![[5.0, 1.0], [5.0 + 1e-8, 1e-8], [5.0 + 1e-8, 0.0]];
    let model = KernelPca::new().kernel(LINEAR).n_components(2);
    let model = model.fit(x.view()).unwrap();
    let smallest = model
        .eigenvalues()
        .iter()
        .fold(f64::INFINITY, |m, &v| m.min(v));
    assert_eq!(smallest, 0.0);
}
