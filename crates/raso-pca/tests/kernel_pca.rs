//! Kernel PCA numerical and fitted-state contracts, written before implementation.
use ndarray::{Array2, array};
use proptest::prelude::*;
use raso_pca::{Kernel, KernelPca};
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
    let mut m = KernelPca::new()
        .n_components(3)
        .kernel(Kernel::Rbf { gamma });
    let y = m.fit_transform(x.view()).unwrap();
    let e = m.eigenvalues().unwrap();
    close(e[0], 1. - b, 1e-11);
    close(e[1], 1. - 4. * a / 3. + b / 3., 1e-11);
    close(e[2], 0., 1e-11);
    close(error(&y.dot(&y.t()), &centered(&k)), 0., 1e-20);
}

#[test]
fn analytic_polynomial_kernel_matches_explicit_feature_map() {
    let x = array![[-1.], [0.], [1.]];
    let k = array![[4., 1., 0.], [1., 1., 1.], [0., 1., 4.]];
    let mut m = KernelPca::new().n_components(3).kernel(Kernel::Polynomial {
        gamma: 1.,
        degree: 2,
        coef0: 1.,
    });
    let y = m.fit_transform(x.view()).unwrap();
    let e = m.eigenvalues().unwrap();
    close(e[0], 4., 1e-11);
    close(e[1], 2. / 3., 1e-11);
    close(error(&y.dot(&y.t()), &centered(&k)), 0., 1e-20);
}

#[test]
fn cosine_kernel_matches_normalized_linear_gram_including_zero_row() {
    let x = array![[2., 0.], [0., 3.], [-4., 0.], [0., -5.], [0., 0.]];
    let u = array![[1., 0.], [0., 1.], [-1., 0.], [0., -1.], [0., 0.]];
    let mut m = KernelPca::new().n_components(5).kernel(Kernel::Cosine);
    let y = m.fit_transform(x.view()).unwrap();
    close(error(&y.dot(&y.t()), &centered(&u.dot(&u.t()))), 0., 1e-18);
}

#[test]
fn out_of_sample_uses_training_center_not_query_batch_mean() {
    let x = array![[-1.], [1.]];
    let mut m = KernelPca::new()
        .n_components(1)
        .kernel(Kernel::Rbf { gamma: 1. });
    let train = m.fit_transform(x.view()).unwrap();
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
        let mut m = KernelPca::new()
            .n_components(x.nrows())
            .kernel(Kernel::Rbf { gamma: 1. });
        let y = m.fit_transform(x.view()).unwrap();
        assert!(y.iter().all(|v| v.is_finite() && v.abs() < 1e-10));
        assert!(m.eigenvalues().unwrap().iter().all(|v| v.abs() < 1e-10));
        assert!(m.transform(x.view()).unwrap().iter().all(|v| v.is_finite()));
    }
}

#[test]
fn owns_training_data_and_preserves_input() {
    let mut x = array![[1., 2.], [3., 1.], [2., 4.]];
    let saved = x.clone();
    let mut m = KernelPca::new().n_components(2);
    let y = m.fit_transform(x.view()).unwrap();
    assert_eq!(x, saved);
    x.fill(100.);
    close(error(&y, &m.transform(saved.view()).unwrap()), 0., 1e-20);
}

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

#[test]
fn cosine_is_invariant_to_extreme_positive_row_scaling() {
    let x = array![[1., 2.], [2., -1.], [-1., -2.], [-2., 1.]];
    let mut a = KernelPca::new().n_components(2).kernel(Kernel::Cosine);
    let y = a.fit_transform(x.view()).unwrap();
    for scale in [1e-200, 1e200] {
        let mut b = KernelPca::new().n_components(2).kernel(Kernel::Cosine);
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
  let x=Array2::from_shape_vec((6,2),v).unwrap();let mut a=KernelPca::new().n_components(5).kernel(Kernel::Rbf{gamma:0.5});let y=a.fit_transform(x.view()).unwrap();
  let z=Array2::from_shape_fn((6,2),|(i,j)|-x[[5-i,j]]+10.);let mut b=KernelPca::new().n_components(5).kernel(Kernel::Rbf{gamma:0.5});let w=b.fit_transform(z.view()).unwrap();
  let g=y.dot(&y.t());let h=w.dot(&w.t());for i in 0..6 {for j in 0..6 {prop_assert!((g[[i,j]]-h[[5-i,5-j]]).abs()<1e-9);}}
  for col in y.columns(){prop_assert!(col.sum().abs()<1e-8);}
  let e=a.eigenvalues().unwrap();for j in 1..e.len(){prop_assert!(e[j]<=e[j-1]+1e-12);prop_assert!(e[j]>=0.);}
 }
}
