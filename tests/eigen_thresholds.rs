//! Constructed spectra for estimator rank decisions near the eigensolver's accuracy limit.

use ndarray::{Array2, array};
use raso::projection::mds::Mds;
use raso::projection::pca::{Kernel, KernelPca, Pca, TruncatedSvd};

// Centered points with Gram eigenvalues 2, 2 * small², 0, 0.
fn axis_pairs(small: f64) -> Array2<f64> {
    array![[1., 0.], [-1., 0.], [0., small], [0., -small]]
}

#[test]
fn kernel_pca_classifies_both_sides_of_the_positive_eigenvalue_cutoff() {
    let estimator = KernelPca::new().n_components(2).kernel(Kernel::Polynomial {
        gamma: 1.,
        degree: 1,
        coef0: 0.,
    });
    for (factor, keep) in [(0.5_f64, false), (2., true)] {
        let x = axis_pairs((factor * 1e-12).sqrt());
        let model = estimator.fit(x.view()).unwrap();
        let embedding = model.embedding();
        assert_eq!(embedding.dim(), (4, 2));
        assert!((model.eigenvalues()[0] - 2.).abs() < 1e-14);
        if keep {
            let expected = 2. * factor * 1e-12;
            assert!((model.eigenvalues()[1] / expected - 1.).abs() < 0.01);
            assert!((embedding.column(1).dot(&embedding.column(1)) / expected - 1.).abs() < 0.01);
        } else {
            assert_eq!(model.eigenvalues()[1], 0.);
            assert!(embedding.column(1).iter().all(|&value| value == 0.));
        }
    }
}

#[test]
fn mds_classifies_both_sides_of_the_positive_eigenvalue_cutoff() {
    let estimator = Mds::new().n_components(2);
    for (factor, keep) in [(0.5, false), (2., true)] {
        let ratio = factor * 64. * f64::EPSILON * 4.;
        let x = axis_pairs(ratio.sqrt());
        let model = estimator.fit(x.view()).unwrap();
        let embedding = model.embedding();
        assert_eq!(embedding.dim(), (4, 2));
        // The spectrum reports the positive mode even when the embedding drops it.
        let expected = 2. * ratio;
        assert!((model.eigenvalues()[1] / expected - 1.).abs() < 0.01);
        if keep {
            assert!((embedding.column(1).dot(&embedding.column(1)) / expected - 1.).abs() < 0.01);
        } else {
            assert!(embedding.column(1).iter().all(|&value| value == 0.));
        }
    }
}

#[test]
fn pca_and_truncated_svd_keep_a_tiny_positive_mode_beside_an_exact_zero() {
    let small = 2.0_f64.powi(-24);
    let x = array![
        [1., 0., 0.],
        [-1., 0., 0.],
        [0., small, 0.],
        [0., -small, 0.]
    ];

    let pca = Pca::new().n_components(3).fit(x.view()).unwrap();
    let pca_scores = pca.transform(x.view()).unwrap();
    let pca_rebuilt = pca.inverse_transform(pca_scores.view()).unwrap();
    let variance = 2. * small * small / 3.;
    assert!((pca.explained_variance()[1] / variance - 1.).abs() < 1e-14);
    assert_eq!(pca.explained_variance()[2], 0.);

    let svd = TruncatedSvd::new().n_components(3).fit(x.view()).unwrap();
    let svd_scores = svd.transform(x.view()).unwrap();
    let svd_rebuilt = svd.inverse_transform(svd_scores.view()).unwrap();
    let singular = 2.0_f64.sqrt() * small;
    assert!((svd.singular_values()[1] / singular - 1.).abs() < 1e-14);
    assert_eq!(svd.singular_values()[2], 0.);

    for rebuilt in [pca_rebuilt, svd_rebuilt] {
        assert_eq!(rebuilt.dim(), x.dim());
        for (actual, expected) in rebuilt.iter().zip(x.iter()) {
            assert!((actual - expected).abs() <= expected.abs().max(small) * 1e-14);
        }
    }
}
