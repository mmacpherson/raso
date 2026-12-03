use ndarray::{Array1, Array2, array};
use proptest::prelude::*;
use raso::cluster::{ClusterError, CovarianceType, Covariances, GaussianMixture, Precisions};

const TYPES: [CovarianceType; 4] = [
    CovarianceType::Full,
    CovarianceType::Diag,
    CovarianceType::Spherical,
    CovarianceType::Tied,
];
fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} != {b}");
}
fn sample() -> Array2<f64> {
    array![[-2., 0.], [2., 0.], [0., -1.], [0., 1.]]
}
fn blobs() -> Array2<f64> {
    array![
        [-12., 0.],
        [-8., 0.],
        [-10., -1.],
        [-10., 1.],
        [8., 0.],
        [12., 0.],
        [10., -1.],
        [10., 1.]
    ]
}
fn model(t: CovarianceType, k: usize) -> GaussianMixture {
    GaussianMixture::new()
        .n_components(k)
        .covariance_type(t)
        .random_state(42)
        .n_init(3)
        .max_iter(200)
        .tol(1e-9)
        .reg_covar(0.1)
}

#[test]
fn one_component_closed_form_gaussian_all_covariances() {
    let x = sample();
    for t in TYPES {
        let mut g = model(t, 1);
        g.fit(x.view()).unwrap();
        assert!(g.converged());
        assert!(g.n_iter().unwrap() > 0);
        close(g.weights().unwrap()[0], 1., 1e-12);
        for &m in g.means().unwrap() {
            close(m, 0., 1e-12);
        }
        let (v0, v1, p) = match t {
            CovarianceType::Spherical => (1.35, 1.35, 3.),
            CovarianceType::Diag => (2.1, 0.6, 4.),
            _ => (2.1, 0.6, 5.),
        };
        match g.covariances().unwrap() {
            Covariances::Full(c) => {
                assert_eq!(c.dim(), (1, 2, 2));
                close(c[[0, 0, 0]], v0, 1e-12);
                close(c[[0, 1, 1]], v1, 1e-12);
                close(c[[0, 0, 1]], 0., 1e-12);
            }
            Covariances::Tied(c) => {
                assert_eq!(c.dim(), (2, 2));
                close(c[[0, 0]], v0, 1e-12);
                close(c[[1, 1]], v1, 1e-12);
            }
            Covariances::Diag(c) => {
                assert_eq!(c.dim(), (1, 2));
                close(c[[0, 0]], v0, 1e-12);
                close(c[[0, 1]], v1, 1e-12);
            }
            Covariances::Spherical(c) => close(c[0], v0, 1e-12),
        }
        let scores = g.score_samples(x.view()).unwrap();
        for (i, row) in x.rows().into_iter().enumerate() {
            let expected = -(2. * std::f64::consts::PI).ln()
                - 0.5 * (v0 * v1).ln()
                - 0.5 * (row[0] * row[0] / v0 + row[1] * row[1] / v1);
            close(scores[i], expected, 1e-10);
        }
        close(g.lower_bound().unwrap(), scores.mean().unwrap(), 1e-10);
        close(g.aic(x.view()).unwrap(), -2. * scores.sum() + 2. * p, 1e-9);
        close(
            g.bic(x.view()).unwrap(),
            -2. * scores.sum() + 4_f64.ln() * p,
            1e-9,
        );
        assert!(g.predict(x.view()).unwrap().iter().all(|&l| l == 0));
        assert!(g.predict_proba(x.view()).unwrap().iter().all(|&p| p == 1.));
    }
}

#[test]
fn correlated_gaussian_preserves_full_and_tied_off_diagonal() {
    let x = array![[-2., -2.], [2., 2.], [-1., 1.], [1., -1.]];
    for t in [CovarianceType::Full, CovarianceType::Tied] {
        let mut g = model(t, 1);
        g.fit(x.view()).unwrap();
        let c = match g.covariances().unwrap() {
            Covariances::Full(c) => c.index_axis(ndarray::Axis(0), 0),
            Covariances::Tied(c) => c.view(),
            _ => unreachable!(),
        };
        close(c[[0, 0]], 2.6, 1e-10);
        close(c[[1, 1]], 2.6, 1e-10);
        close(c[[0, 1]], 1.5, 1e-10);
        let origin = array![[0., 0.]];
        close(
            g.score_samples(origin.view()).unwrap()[0],
            -(2. * std::f64::consts::PI).ln() - 0.5 * (2.6_f64 * 2.6 - 1.5 * 1.5).ln(),
            1e-10,
        );
    }
}

#[test]
fn separated_mixture_probabilities_and_parameter_counts() {
    let x = blobs();
    for t in TYPES {
        let mut g = model(t, 2);
        g.fit(x.view()).unwrap();
        let p = g.predict_proba(x.view()).unwrap();
        let labels = g.predict(x.view()).unwrap();
        for (i, row) in p.rows().into_iter().enumerate() {
            close(row.sum(), 1., 1e-12);
            assert!(row.iter().all(|v| v.is_finite() && *v >= 0. && *v <= 1.));
            assert!(row[labels[i] as usize] > 0.999);
        }
        for i in 0..4 {
            assert_eq!(labels[i], labels[0]);
            assert_eq!(labels[i + 4], labels[4]);
        }
        assert_ne!(labels[0], labels[4]);
        for &w in g.weights().unwrap() {
            close(w, 0.5, 1e-8);
        }
        let params = match t {
            CovarianceType::Full => 11.,
            CovarianceType::Tied => 8.,
            CovarianceType::Diag => 9.,
            CovarianceType::Spherical => 7.,
        };
        let ll = g.score_samples(x.view()).unwrap().sum();
        close(g.aic(x.view()).unwrap(), -2. * ll + 2. * params, 1e-8);
        close(
            g.bic(x.view()).unwrap(),
            -2. * ll + 8_f64.ln() * params,
            1e-8,
        );
        let far = array![[1e4, 1e4]];
        let pp = g.predict_proba(far.view()).unwrap();
        close(pp.sum(), 1., 1e-8);
        assert!(g.score_samples(far.view()).unwrap()[0].is_finite());
    }
}

#[test]
fn singular_data_regularization_and_validation() {
    let x = Array2::from_elem((8, 3), 7.);
    for t in TYPES {
        let mut g = model(t, 2);
        g.fit(x.view()).unwrap();
        assert!(
            g.score_samples(x.view())
                .unwrap()
                .iter()
                .all(|v| v.is_finite())
        );
        assert!(model(t, 1).reg_covar(0.).fit(x.view()).is_err());
    }
    for mut g in [
        GaussianMixture::new().n_components(0),
        GaussianMixture::new().n_components(9),
        GaussianMixture::new().n_init(0),
        GaussianMixture::new().max_iter(0),
        GaussianMixture::new().tol(-1.),
        GaussianMixture::new().tol(f64::NAN),
        GaussianMixture::new().reg_covar(-1.),
        GaussianMixture::new().reg_covar(f64::INFINITY),
    ] {
        assert!(g.fit(x.view()).is_err());
    }
    let mut g = GaussianMixture::new();
    assert!(g.predict(x.view()).is_err());
    assert!(g.predict_proba(x.view()).is_err());
    assert!(g.score_samples(x.view()).is_err());
    assert!(g.aic(x.view()).is_err());
    assert!(g.bic(x.view()).is_err());
    for bad in [
        Array2::zeros((0, 2)),
        Array2::zeros((2, 0)),
        array![[f64::NAN]],
        array![[f64::INFINITY]],
    ] {
        assert!(g.fit(bad.view()).is_err());
    }
    g.fit(x.view()).unwrap();
    assert!(g.predict(Array2::zeros((2, 2)).view()).is_err());
    assert!(g.predict(array![[7., 7., f64::NAN]].view()).is_err());
}

#[test]
fn seeds_restarts_iteration_limit_and_failed_refit_state() {
    let x = blobs();
    for t in TYPES {
        let mut a = model(t, 2);
        let mut b = model(t, 2);
        a.fit(x.view()).unwrap();
        b.fit(x.view()).unwrap();
        assert_eq!(a.means(), b.means());
        assert_eq!(
            a.predict_proba(x.view()).unwrap(),
            b.predict_proba(x.view()).unwrap()
        );
        let mut one = model(t, 2).n_init(1);
        one.fit(x.view()).unwrap();
        assert!(a.lower_bound().unwrap() + 1e-10 >= one.lower_bound().unwrap());
        let old = a.means().unwrap().clone();
        assert!(a.fit(array![[f64::NAN, 0.]].view()).is_err());
        assert_eq!(a.means().unwrap(), old);
        let mut short = model(t, 2).max_iter(1);
        short.fit(x.view()).unwrap();
        assert_eq!(short.n_iter(), Some(1));
        assert!(short.lower_bound().unwrap().is_finite());
    }
}

proptest! {
 #![proptest_config(ProptestConfig::with_cases(32))]
 #[test]
 fn one_gaussian_translation_scale_and_permutation(shift in -1000_f64..1000.,scale in 0.01_f64..100., reverse in any::<bool>()) {
  let x=sample().mapv(|v|v*scale+shift);
  let mut perm=x.clone();if reverse {perm.invert_axis(ndarray::Axis(0));}
  for t in TYPES {
   let mut a=model(t,1).reg_covar(0.1*scale*scale);let mut b=model(t,1).reg_covar(0.1*scale*scale);
   a.fit(x.view()).unwrap();b.fit(perm.view()).unwrap();
   for &m in a.means().unwrap() {prop_assert!((m-shift).abs()<1e-8);}
   let aa=a.score_samples(x.view()).unwrap();let bb=b.score_samples(x.view()).unwrap();
   for i in 0..4 {prop_assert!((aa[i]-bb[i]).abs()<1e-8);}
   prop_assert!(a.weights().unwrap().iter().all(|w|w.is_finite()&&*w>0.));
  }
 }
}

#[test]
fn centered_moments_survive_large_offset_and_extreme_overflow_is_explicit() {
    let offset = 1e12;
    let x = sample().mapv(|v| v + offset);
    for t in TYPES {
        let mut g = model(t, 1);
        g.fit(x.view()).unwrap();
        let mut base = model(t, 1);
        base.fit(sample().view()).unwrap();
        let a = g.score_samples(x.view()).unwrap();
        let b = base.score_samples(sample().view()).unwrap();
        for i in 0..4 {
            close(a[i], b[i], 1e-8);
        }
        let huge = array![[-1e308, 0.], [1e308, 0.], [0., 1e308]];
        assert!(g.fit(huge.view()).is_err());
        assert!(g.score_samples(array![[1e308, 1e308]].view()).is_err());
    }
}

#[test]
fn fitted_covariance_contract_survives_builder_changes() {
    let x = blobs();
    let mut g = model(CovarianceType::Full, 2);
    g.fit(x.view()).unwrap();
    let p = g.predict_proba(x.view()).unwrap();
    let aic = g.aic(x.view()).unwrap();
    let g = g.covariance_type(CovarianceType::Spherical).n_components(4);
    assert_eq!(g.predict_proba(x.view()).unwrap(), p);
    close(g.aic(x.view()).unwrap(), aic, 1e-12);
}

#[test]
fn overlapping_components_match_sklearn_1_9_1_likelihood() {
    let x = array![
        [-3., -2.],
        [-2., 0.],
        [-2., -1.],
        [-1., -1.],
        [0., 0.],
        [1., 1.],
        [2., 0.],
        [2., 2.],
        [3., 1.],
        [4., 2.]
    ];
    for (t, expected) in [
        (CovarianceType::Full, -3.0510884725756244),
        (CovarianceType::Diag, -3.2538257332839087),
        (CovarianceType::Spherical, -3.303422765830754),
        (CovarianceType::Tied, -3.0682980612648665),
    ] {
        let mut g = model(t, 2).n_init(20).max_iter(2000).tol(1e-10);
        g.fit(x.view()).unwrap();
        close(g.lower_bound().unwrap(), expected, 1e-6);
    }
}

#[test]
fn distant_duplicate_components_preserve_exact_centers_and_regularization() {
    for scale in [1e12, 1e150, 1e154] {
        let x = array![[0.], [0.], [scale], [scale]];
        for t in TYPES {
            let mut g = model(t, 2).reg_covar(1e-6);
            g.fit(x.view()).unwrap();
            let mut centers = g.means().unwrap().column(0).to_vec();
            centers.sort_by(f64::total_cmp);
            assert_eq!(centers, vec![0., scale]);
            let variances: Vec<f64> = match g.covariances().unwrap() {
                Covariances::Full(c) => c.iter().copied().collect(),
                Covariances::Diag(c) => c.iter().copied().collect(),
                Covariances::Spherical(c) => c.to_vec(),
                Covariances::Tied(c) => c.iter().copied().collect(),
            };
            for v in variances {
                close(v, 1e-6, 1e-18);
            }
            let expected = -(2. * std::f64::consts::PI * 1e-6).ln() / 2. - 2_f64.ln();
            for &s in &g.score_samples(x.view()).unwrap() {
                close(s, expected, 1e-12);
            }
        }
    }
}

// Fixed-initialisation references from scikit-learn 1.9.1, generated with
// `uv run --with scikit-learn==1.9.1 --with numpy python -I gen.py` where gen.py runs
// `GaussianMixture(2, covariance_type=ct, weights_init=W, means_init=MU,
// precisions_init=P[ct], max_iter=5, tol=0., reg_covar=1e-6).fit(Y)` on the
// values below and prints weights_, means_, covariances_ and
// score_samples(Y).mean(). sklearn's lower_bound_ lags one E-step behind the
// final parameters, so raso's lower_bound() is compared with the mean score.
fn init_data() -> Array2<f64> {
    array![
        [-3., 0.2],
        [-2., 1.],
        [-2.5, -0.5],
        [-1.5, 0.4],
        [-2.2, 0.1],
        [2., -1.],
        [3., 0.3],
        [2.5, 1.1],
        [1.8, 0.],
        [2.6, -0.4],
        [0.1, 0.2],
        [0.3, -0.2]
    ]
}
fn init_precisions(kind: CovarianceType) -> Precisions {
    match kind {
        CovarianceType::Full => {
            Precisions::Full(array![[[1., 0.2], [0.2, 0.5]], [[0.8, -0.1], [-0.1, 1.5]]])
        }
        CovarianceType::Tied => Precisions::Tied(array![[1., 0.2], [0.2, 0.5]]),
        CovarianceType::Diag => Precisions::Diag(array![[1., 0.5], [0.8, 1.5]]),
        CovarianceType::Spherical => Precisions::Spherical(array![1., 0.8]),
    }
}
fn fixed_init(kind: CovarianceType) -> GaussianMixture {
    GaussianMixture::new()
        .n_components(2)
        .covariance_type(kind)
        .weights_init(array![0.4, 0.6])
        .means_init(array![[-1., 0.], [1., 0.5]])
        .precisions_init(init_precisions(kind))
}
fn flat(c: &Covariances) -> Vec<f64> {
    match c {
        Covariances::Full(a) => a.iter().copied().collect(),
        Covariances::Diag(a) | Covariances::Tied(a) => a.iter().copied().collect(),
        Covariances::Spherical(a) => a.to_vec(),
    }
}

#[test]
fn fixed_init_matches_sklearn_after_five_iterations() {
    // (type, weights, means, covariances, mean training log likelihood)
    type Case = (CovarianceType, [f64; 2], [f64; 4], Vec<f64>, f64);
    let cases: [Case; 4] = [
        (
            CovarianceType::Full,
            [0.4159395043358479, 0.5840604956641521],
            [
                -2.2410999395724653,
                0.2397871603981703,
                1.7529496898010732,
                4.5037690416888847e-04,
            ],
            vec![
                0.25000659071327136,
                0.10357303798189205,
                0.10357303798189207,
                0.23468421635133774,
                1.118134821823606,
                0.07986487476414271,
                0.07986487476414271,
                0.36264075237033117,
            ],
            -2.6122313777833632,
        ),
        (
            CovarianceType::Tied,
            [0.43963860040008795, 0.560361399599912],
            [
                -2.1158448958462457,
                0.23462098144340487,
                1.823597692613694,
                -0.005618588126379726,
            ],
            vec![
                0.8091737903026404,
                0.09065425450527215,
                0.09065425450527217,
                0.3091158553410932,
            ],
            -2.7533374926119714,
        ),
        (
            CovarianceType::Diag,
            [0.415516969152919, 0.584483030847081],
            [
                -2.2417256849006457,
                2.3954704591430362e-01,
                1.7505071574892659,
                7.940992084590052e-4,
            ],
            vec![
                0.24990328069114373,
                0.23482560754898277,
                1.1255532723890116,
                0.3625706941486964,
            ],
            -2.6587370241106667,
        ),
        (
            CovarianceType::Spherical,
            [0.4165936802735649, 0.5834063197264351],
            [
                -2.2400595443538793,
                0.2399582787256804,
                1.7566853179813715,
                5.981689326789995e-5,
            ],
            vec![0.24248810353044795, 0.7347990155768115],
            -2.746151312107847,
        ),
    ];
    let x = init_data();
    for (kind, weights, means, covariances, score) in cases {
        let mut m = fixed_init(kind).max_iter(5).tol(0.);
        m.fit(x.view()).unwrap();
        for (a, b) in m.weights().unwrap().iter().zip(weights) {
            close(*a, b, 1e-10);
        }
        for (a, b) in m.means().unwrap().iter().zip(means) {
            close(*a, b, 1e-10);
        }
        let got = flat(m.covariances().unwrap());
        assert_eq!(got.len(), covariances.len());
        for (a, b) in got.iter().zip(&covariances) {
            close(*a, *b, 1e-10);
        }
        close(m.lower_bound().unwrap(), score, 1e-10);
        assert_eq!(m.n_iter(), Some(5));
        assert!(!m.converged());
    }
}

#[test]
fn complete_fixed_init_ignores_n_init_and_seed() {
    let x = init_data();
    for kind in TYPES {
        let mut a = fixed_init(kind);
        a.fit(x.view()).unwrap();
        let mut b = fixed_init(kind).n_init(5).random_state(99);
        b.fit(x.view()).unwrap();
        assert_eq!(a.means(), b.means());
        assert_eq!(
            flat(a.covariances().unwrap()),
            flat(b.covariances().unwrap())
        );
        assert_eq!(a.lower_bound(), b.lower_bound());
    }
}

#[test]
fn partial_init_is_used_by_every_restart() {
    // Only means are fixed, so each restart estimates weights and covariances
    // from its own seeded k-means labelling; component order follows the
    // given means whatever k-means returns, and fits stay deterministic.
    let x = init_data();
    let means = array![[2.2, 0.], [-2.2, 0.2]];
    let fit = |seed| {
        let mut m = GaussianMixture::new()
            .n_components(2)
            .means_init(means.clone())
            .n_init(3)
            .random_state(seed);
        m.fit(x.view()).unwrap();
        m.means().unwrap().clone()
    };
    for seed in 0..4 {
        let got = fit(seed);
        assert!(got[[0, 0]] > 0. && got[[1, 0]] < 0., "{got}");
        assert_eq!(got, fit(seed));
    }
}

#[test]
fn fixed_init_validation() {
    let x = init_data();
    let invalid = |m: GaussianMixture| {
        let mut m = m;
        assert!(
            matches!(m.fit(x.view()), Err(ClusterError::InvalidParameter(_))),
            "expected InvalidParameter"
        );
    };
    let base = || GaussianMixture::new().n_components(2);
    // weights: shape, range, finiteness, normalization (1e-8 absolute).
    invalid(base().weights_init(array![1.]));
    invalid(base().weights_init(array![-0.1, 1.1]));
    invalid(base().weights_init(array![f64::NAN, 0.5]));
    invalid(base().weights_init(array![0.5, 0.5 + 2e-8]));
    let mut ok = base().weights_init(array![0.5, 0.5 + 5e-9]);
    ok.fit(x.view()).unwrap();
    let mut zero = base().weights_init(array![0., 1.]);
    zero.fit(x.view()).unwrap();
    // means: shape and finiteness.
    invalid(base().means_init(array![[0., 0.]]));
    invalid(base().means_init(array![[0., 0., 0.], [1., 1., 1.]]));
    invalid(base().means_init(array![[0., f64::INFINITY], [1., 1.]]));
    // precisions: layout must match the covariance type.
    invalid(base().precisions_init(Precisions::Spherical(array![1., 1.])));
    let full = |p: ndarray::Array3<f64>| base().precisions_init(Precisions::Full(p));
    invalid(full(array![[[1., 0.], [0., 1.]]]));
    invalid(full(array![[[1., 0.5], [0., 1.]], [[1., 0.], [0., 1.]]]));
    invalid(full(array![[[1., 2.], [2., 1.]], [[1., 0.], [0., 1.]]]));
    invalid(full(array![
        [[1., 0.], [0., f64::NAN]],
        [[1., 0.], [0., 1.]]
    ]));
    let tied = |p| {
        base()
            .covariance_type(CovarianceType::Tied)
            .precisions_init(Precisions::Tied(p))
    };
    invalid(tied(array![[1., 0.], [0., 0.]]));
    invalid(tied(array![[1.]]));
    let diag = |p| {
        base()
            .covariance_type(CovarianceType::Diag)
            .precisions_init(Precisions::Diag(p))
    };
    invalid(diag(array![[1., 0.], [1., 1.]]));
    invalid(diag(array![[1., 1.]]));
    invalid(diag(array![[1., 1e-320], [1., 1.]]));
    let spherical = |p: Array1<f64>| {
        base()
            .covariance_type(CovarianceType::Spherical)
            .precisions_init(Precisions::Spherical(p))
    };
    invalid(spherical(array![1., -1.]));
    invalid(spherical(array![1., 1., 1.]));
    invalid(spherical(array![1., f64::INFINITY]));
}
