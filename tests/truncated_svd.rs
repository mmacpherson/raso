//! Dense uncentered SVD contracts, written before implementation.
use ndarray::{Array2, array};
use proptest::prelude::*;
use raso::projection::pca::{Pca, TruncatedSvd};

fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} != {b}");
}
fn error(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    (a - b).iter().map(|v| v * v).sum()
}

#[test]
fn analytic_singular_values_scores_and_population_variance() {
    let x = array![[3., 0.], [0., 2.], [0., 0.]];
    let m = TruncatedSvd::new().n_components(2);
    let y = m.fit_transform(x.view()).unwrap();
    let m = m.fit(x.view()).unwrap();
    let s = m.singular_values();
    close(s[0], 3., 1e-12);
    close(s[1], 2., 1e-12);
    let v = m.explained_variance();
    close(v[0], 2., 1e-12);
    close(v[1], 8. / 9., 1e-12);
    let r = m.explained_variance_ratio();
    close(r[0], 9. / 13., 1e-12);
    close(r[1], 4. / 13., 1e-12);
    for k in 0..2 {
        close(y.column(k).mapv(|v| v * v).sum(), s[k] * s[k], 1e-12);
    }
    close(
        error(&x, &m.inverse_transform(y.view()).unwrap()),
        0.,
        1e-24,
    );
}

#[test]
fn uncentered_svd_keeps_mean_direction_unlike_pca() {
    let x = array![[10., 0.], [10., 1.], [10., -1.]];
    let s = TruncatedSvd::new().n_components(1);
    let y = s.fit_transform(x.view()).unwrap();
    let s = s.fit(x.view()).unwrap();
    close(s.singular_values()[0], 300_f64.sqrt(), 1e-12);
    close(s.components()[[0, 0]].abs(), 1., 1e-12);
    assert!(y.column(0).sum().abs() > 20.);
    let p = Pca::new().n_components(1);
    let p = p.fit(x.view()).unwrap();
    close(p.components()[[0, 1]].abs(), 1., 1e-12);
    close(s.explained_variance()[0], 0., 1e-12);
}

#[test]
fn fit_transform_agrees_with_transform_and_does_not_mutate_input() {
    let x = array![[1., 2., 3.], [4., 2., 1.], [0., 3., 1.], [2., 2., 0.]];
    let before = x.clone();
    let m = TruncatedSvd::new().n_components(2);
    let y = m.fit_transform(x.view()).unwrap();
    let m = m.fit(x.view()).unwrap();
    assert_eq!(x, before);
    assert_eq!(y, m.transform(x.view()).unwrap());
    let z = array![[2., 1., 4.]];
    close(
        error(&m.transform(z.view()).unwrap(), &z.dot(&m.components().t())),
        0.,
        1e-24,
    );
}

#[test]
fn rank_deficient_and_zero_inputs_have_orthonormal_axes_and_finite_ratios() {
    for x in [
        Array2::zeros((4, 3)),
        array![[1., 2., 3.], [2., 4., 6.], [3., 6., 9.], [4., 8., 12.]],
    ] {
        let m = TruncatedSvd::new().n_components(3);
        let y = m.fit_transform(x.view()).unwrap();
        let m = m.fit(x.view()).unwrap();
        let c = m.components();
        close(error(&c.dot(&c.t()), &Array2::eye(3)), 0., 1e-20);
        assert!(
            y.iter()
                .chain(m.explained_variance_ratio().iter())
                .all(|v| v.is_finite())
        );
        close(
            error(&x, &m.inverse_transform(y.view()).unwrap()),
            0.,
            1e-20,
        );
    }
}

#[test]
fn one_sample_and_one_feature_are_supported() {
    let x = array![[3., 4.]];
    let params = TruncatedSvd::new().n_components(1);
    let y = params.fit_transform(x.view()).unwrap();
    let m = params.fit(x.view()).unwrap();
    close(m.singular_values()[0], 5., 1e-12);
    close(
        error(&x, &m.inverse_transform(y.view()).unwrap()),
        0.,
        1e-24,
    );
    assert_eq!(m.explained_variance_ratio()[0], 0.);
    let x = array![[1.], [2.], [3.]];
    assert!(params.fit_transform(x.view()).is_ok());
}

#[test]
fn very_small_and_large_representable_scales_preserve_axes() {
    let x = array![[3., 0.], [0., 2.], [0., 0.]];
    for scale in [1e-100, 1e100] {
        let m = TruncatedSvd::new().n_components(2);
        let m = m.fit((&x * scale).view()).unwrap();
        close(m.singular_values()[0] / scale, 3., 1e-12);
        close(m.explained_variance_ratio()[0], 9. / 13., 1e-12);
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]
    #[test]
    fn reconstruction_bounds_orthogonality_order_and_row_permutation(v in prop::collection::vec(-10.0f64..10.,24)) {
        let x=Array2::from_shape_vec((8,3),v).unwrap(); let mut prev=f64::INFINITY;
        for k in 1..=3 {
            let m=TruncatedSvd::new().n_components(k);let y=m.fit_transform(x.view()).unwrap();let m = m.fit(x.view()).unwrap();
            let c=m.components();prop_assert!(error(&c.dot(&c.t()),&Array2::eye(k))<1e-18);
            let residual=error(&x,&m.inverse_transform(y.view()).unwrap());prop_assert!(residual<=prev+1e-8);prev=residual;
            let s=m.singular_values();for j in 1..k {prop_assert!(s[j]<=s[j-1]+1e-10);}
            prop_assert!(m.explained_variance_ratio().sum()<=1.+1e-10);
        }
        prop_assert!(prev<1e-18);
        let mut reversed=x.clone();for i in 0..8 {reversed.row_mut(i).assign(&x.row(7-i));}
        let a=TruncatedSvd::new().n_components(2);let a = a.fit(x.view()).unwrap();
        let b=TruncatedSvd::new().n_components(2);let b = b.fit(reversed.view()).unwrap();
        prop_assert!(error(&a.components().t().dot(a.components()),&b.components().t().dot(b.components()))<1e-16);
    }
}

#[test]
fn centered_variance_preserves_representable_variation_on_large_offset() {
    let x = array![[1e16], [1e16 + 2.], [1e16 + 4.]];
    let m = TruncatedSvd::new().n_components(1);
    let m = m.fit(x.view()).unwrap();
    close(m.explained_variance()[0], 8. / 3., 1e-12);
    close(m.explained_variance_ratio()[0], 1., 1e-12);
}

// BATCH 2 PENDING: awaiting replacement by Sonnet; see the commit message and
// the PR's pending list. Do not merge while this block exists.
/*
#[test]
fn rejects_invalid_shapes_dimensions_and_nonfinite_values() {
    assert!(
        TruncatedSvd::new()
            .fit(Array2::zeros((0, 3)).view())
            .is_err()
    );
    assert!(
        TruncatedSvd::new()
            .fit(Array2::zeros((3, 0)).view())
            .is_err()
    );
    let x = array![[1., 2.], [3., 4.]];
    for k in [0, 3] {
        assert!(TruncatedSvd::new().n_components(k).fit(x.view()).is_err());
    }
    for v in [f64::NAN, f64::INFINITY] {
        assert!(
            TruncatedSvd::new()
                .fit(array![[1., v], [2., 3.]].view())
                .is_err()
        );
    }
    let mut m = TruncatedSvd::new().n_components(1);
    assert!(m.transform(x.view()).is_err());
    assert!(m.inverse_transform(x.view()).is_err());
    m.fit(x.view()).unwrap();
    assert!(m.transform(Array2::zeros((1, 3)).view()).is_err());
    assert!(m.inverse_transform(Array2::zeros((1, 2)).view()).is_err());
}
*/
