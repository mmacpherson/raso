//! Kernel PCA numerical and fitted-state contracts, written before implementation.
use ndarray::{Array2, array};
use proptest::prelude::*;
use raso::projection::pca::{Kernel, KernelPca};
fn close(a: f64, b: f64, t: f64) {
    assert!((a - b).abs() < t, "{a} != {b}");
}
fn error(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    (a - b).iter().map(|x| x * x).sum()
}
fn centered(k: &Array2<f64>) -> Array2<f64> {
    let n = k.nrows();
    let means: Vec<f64> = (0..n).map(|i| k.row(i).sum() / n as f64).collect();
    let all = means.iter().sum::<f64>() / n as f64;
    Array2::from_shape_fn((n, n), |(i, j)| k[[i, j]] - means[i] - means[j] + all)
}

#[test]
fn analytic_rbf_three_point_eigenvalues_and_centered_gram() {
    let x = array![[-1.], [0.], [1.]];
    let gamma = 0.7_f64;
    let a = (-gamma).exp();
    let b = (-4_f64 * gamma).exp();
    let k = array![[1., a, b], [a, 1., a], [b, a, 1.]];
    let m = KernelPca::new()
        .n_components(3)
        .kernel(Kernel::Rbf { gamma });
    let y = m.fit_transform(x.view()).unwrap();
    let m = m.fit(x.view()).unwrap();
    let e = m.eigenvalues();
    close(e[0], 1. - b, 1e-11);
    close(e[1], 1. - 4. * a / 3. + b / 3., 1e-11);
    close(e[2], 0., 1e-11);
    close(error(&y.dot(&y.t()), &centered(&k)), 0., 1e-20);
}

#[test]
fn analytic_polynomial_kernel_matches_explicit_feature_map() {
    let x = array![[-1.], [0.], [1.]];
    let k = array![[4., 1., 0.], [1., 1., 1.], [0., 1., 4.]];
    let m = KernelPca::new().n_components(3).kernel(Kernel::Polynomial {
        gamma: 1.,
        degree: 2,
        coef0: 1.,
    });
    let y = m.fit_transform(x.view()).unwrap();
    let m = m.fit(x.view()).unwrap();
    let e = m.eigenvalues();
    close(e[0], 4., 1e-11);
    close(e[1], 2. / 3., 1e-11);
    close(error(&y.dot(&y.t()), &centered(&k)), 0., 1e-20);
}

#[test]
fn cosine_kernel_matches_normalized_linear_gram_including_zero_row() {
    let x = array![[2., 0.], [0., 3.], [-4., 0.], [0., -5.], [0., 0.]];
    let u = array![[1., 0.], [0., 1.], [-1., 0.], [0., -1.], [0., 0.]];
    let m = KernelPca::new().n_components(5).kernel(Kernel::Cosine);
    let y = m.fit_transform(x.view()).unwrap();
    close(error(&y.dot(&y.t()), &centered(&u.dot(&u.t()))), 0., 1e-18);
}

#[test]
fn out_of_sample_uses_training_center_not_query_batch_mean() {
    let x = array![[-1.], [1.]];
    let m = KernelPca::new()
        .n_components(1)
        .kernel(Kernel::Rbf { gamma: 1. });
    let train = m.fit_transform(x.view()).unwrap();
    let m = m.fit(x.view()).unwrap();
    close(error(&train, &m.transform(x.view()).unwrap()), 0., 1e-22);
    let y = m.transform(array![[0.], [2.]].view()).unwrap();
    close(y[[0, 0]], 0., 1e-12);
    let expected = ((-9_f64).exp() - (-1_f64).exp()).abs() / (2. * (1. - (-4_f64).exp())).sqrt();
    close(y[[1, 0]].abs(), expected, 1e-12);
    let single = m.transform(array![[2.]].view()).unwrap();
    close(single[[0, 0]], y[[1, 0]], 1e-12);
}

#[test]
fn duplicate_constant_and_single_sample_inputs_are_finite_zero_rank() {
    for x in [Array2::from_elem((4, 2), 3.), array![[1., 2.]]] {
        let m = KernelPca::new()
            .n_components(x.nrows())
            .kernel(Kernel::Rbf { gamma: 1. });
        let y = m.fit_transform(x.view()).unwrap();
        let m = m.fit(x.view()).unwrap();
        assert!(y.iter().all(|v| v.is_finite() && v.abs() < 1e-10));
        assert!(m.eigenvalues().iter().all(|v| v.abs() < 1e-10));
        assert!(m.transform(x.view()).unwrap().iter().all(|v| v.is_finite()));
    }
}

#[test]
fn owns_training_data_and_preserves_input() {
    let mut x = array![[1., 2.], [3., 1.], [2., 4.]];
    let saved = x.clone();
    let m = KernelPca::new().n_components(2);
    let y = m.fit_transform(x.view()).unwrap();
    let m = m.fit(x.view()).unwrap();
    assert_eq!(x, saved);
    x.fill(100.);
    close(error(&y, &m.transform(saved.view()).unwrap()), 0., 1e-20);
}

#[test]
fn cosine_is_invariant_to_extreme_positive_row_scaling() {
    let x = array![[1., 2.], [2., -1.], [-1., -2.], [-2., 1.]];
    let a = KernelPca::new().n_components(2).kernel(Kernel::Cosine);
    let y = a.fit_transform(x.view()).unwrap();
    for scale in [1e-200, 1e200] {
        let b = KernelPca::new().n_components(2).kernel(Kernel::Cosine);
        let z = b.fit_transform((&x * scale).view()).unwrap();
        close(error(&y.dot(&y.t()), &z.dot(&z.t())), 0., 1e-18);
    }
}

#[test]
fn nonrepresentable_polynomial_kernel_returns_error() {
    assert!(
        KernelPca::new()
            .kernel(Kernel::Polynomial {
                gamma: 1.,
                degree: 2,
                coef0: 1.
            })
            .fit(array![[1e200, 0.], [0., 1e200]].view())
            .is_err()
    );
}

proptest! {
 #![proptest_config(ProptestConfig::with_cases(24))]
 #[test]
 fn rbf_translation_reflection_and_permutation_preserve_score_gram(v in prop::collection::vec(-3.0f64..3.,12)) {
  let x=Array2::from_shape_vec((6,2),v).unwrap();let a=KernelPca::new().n_components(5).kernel(Kernel::Rbf{gamma:0.5});let y=a.fit_transform(x.view()).unwrap();let a = a.fit(x.view()).unwrap();
  let z=Array2::from_shape_fn((6,2),|(i,j)|-x[[5-i,j]]+10.);let b=KernelPca::new().n_components(5).kernel(Kernel::Rbf{gamma:0.5});let w=b.fit_transform(z.view()).unwrap();
  let g=y.dot(&y.t());let h=w.dot(&w.t());for i in 0..6 {for j in 0..6 {prop_assert!((g[[i,j]]-h[[5-i,5-j]]).abs()<1e-9);}}
  for col in y.columns(){prop_assert!(col.sum().abs()<1e-8);}
  let e=a.eigenvalues();for j in 1..e.len(){prop_assert!(e[j]<=e[j-1]+1e-12);prop_assert!(e[j]>=0.);}
 }
}

#[test]
fn constant_kernel_non_power_of_two_sample_count_has_no_spurious_mode() {
    let x = Array2::from_elem((7, 2), 3.);
    let m = KernelPca::new().n_components(2);
    let y = m.fit_transform(x.view()).unwrap();
    let m = m.fit(x.view()).unwrap();
    assert!(m.eigenvalues().iter().all(|v| *v == 0.));
    assert!(y.iter().all(|v| *v == 0.));
}

#[test]
fn near_constant_rbf_preserves_small_genuine_embedding_mode() {
    let x = array![[0.], [1.], [3.], [7.]];
    // As s tends to zero, H exp(-s² D²) H / s² -> 2 H X Xᵀ H.
    let centered_x = &x - 2.75;
    let expected = 2. * centered_x.dot(&centered_x.t());
    for scale in [1e-4, 1e-5, 1e-6, 1e-7, 1e-8] {
        let m = KernelPca::new()
            .n_components(3)
            .kernel(Kernel::Rbf { gamma: 1. });
        let scaled = &x * scale;
        let y = m.fit_transform(scaled.view()).unwrap();
        let m = m.fit(scaled.view()).unwrap();
        let normalized = &y / scale;
        assert!(error(&normalized.dot(&normalized.t()), &expected) < 1e-8);
        let transformed = m.transform(scaled.view()).unwrap();
        assert!(error(&(&transformed / scale), &normalized) < 1e-12);
    }
}

#[test]
fn polynomial_large_constant_offset_preserves_nonconstant_geometry() {
    let x = array![[0.], [1.], [3.], [7.]];
    let c = 1e12_f64;
    // (c+xy)^2 - c² = 2c xy + x²y²; center the nonconstant terms.
    let shifted = Array2::from_shape_fn((4, 4), |(i, j)| {
        2. * c * x[[i, 0]] * x[[j, 0]] + (x[[i, 0]] * x[[j, 0]]) * (x[[i, 0]] * x[[j, 0]])
    });
    let expected = centered(&shifted) / c;
    let m = KernelPca::new().n_components(3).kernel(Kernel::Polynomial {
        gamma: 1.,
        degree: 2,
        coef0: c,
    });
    let y = m.fit_transform(x.view()).unwrap() / c.sqrt();
    assert!(error(&y.dot(&y.t()), &expected) < 1e-12);
}

#[test]
fn near_constant_cosine_preserves_small_genuine_embedding_mode() {
    let t = [0., 1., 3., 7.];
    let centered_t = array![[-2.75], [-1.75], [0.25], [4.25]];
    let expected = centered_t.dot(&centered_t.t());
    for scale in [1e-4, 1e-5, 1e-6, 1e-7, 1e-8] {
        let x = Array2::from_shape_fn((4, 2), |(i, j)| if j == 0 { 1. } else { t[i] * scale });
        let m = KernelPca::new().n_components(3).kernel(Kernel::Cosine);
        let y = m.fit_transform(x.view()).unwrap();
        let m = m.fit(x.view()).unwrap();
        let normalized = &y / scale;
        assert!(error(&normalized.dot(&normalized.t()), &expected) < 1e-8);
        let z = m.transform(x.view()).unwrap() / scale;
        assert!(error(&z, &normalized) < 1e-12);
        let held = array![[1., 2. * scale], [0., 0.]];
        let both = m.transform(held.view()).unwrap();
        let single = m.transform(array![[1., 2. * scale]].view()).unwrap();
        assert!(both.iter().all(|v| v.is_finite()));
        for k in 0..3 {
            close(both[[0, k]], single[[0, k]], 1e-15);
        }
        let norm = single.row(0).iter().fold(0_f64, |r, v| r.hypot(v / scale));
        close(norm, 0.75, 1e-6);
    }
}

// BATCH 2 PENDING: awaiting replacement by Sonnet; see the commit message and
// the PR's pending list. Do not merge while this block exists.
/*
#[test]
fn rejects_invalid_data_parameters_and_transform_dimensions() {
    let x = array![[1., 2.], [3., 4.]];
    for k in [0, 3] {
        assert!(KernelPca::new().n_components(k).fit(x.view()).is_err());
    }
    for kernel in [
        Kernel::Rbf { gamma: 0. },
        Kernel::Rbf { gamma: f64::NAN },
        Kernel::Polynomial {
            gamma: 1.,
            degree: 0,
            coef0: 1.,
        },
        Kernel::Polynomial {
            gamma: 1.,
            degree: 2,
            coef0: -1.,
        },
    ] {
        assert!(KernelPca::new().kernel(kernel).fit(x.view()).is_err());
    }
    assert!(KernelPca::new().fit(Array2::zeros((0, 2)).view()).is_err());
    assert!(KernelPca::new().fit(Array2::zeros((2, 0)).view()).is_err());
    assert!(
        KernelPca::new()
            .fit(array![[1., f64::NAN], [2., 3.]].view())
            .is_err()
    );
    let mut m = KernelPca::new();
    assert!(m.transform(x.view()).is_err());
    m.fit(x.view()).unwrap();
    assert!(m.transform(Array2::zeros((2, 3)).view()).is_err());
    assert!(m.transform(array![[f64::INFINITY, 0.]].view()).is_err());
}
*/
