//! Test-first KMeans contracts; provenance is in docs/tests-kmeans.md.
use ndarray::{Array2, array};
use proptest::prelude::*;
use raso::cluster::KMeans;

fn close(a: f64, b: f64, eps: f64) {
    assert!((a - b).abs() <= eps, "{a} != {b}");
}
fn assert_consistent(m: &KMeans, x: &Array2<f64>) {
    let labels = m.labels().unwrap();
    assert_eq!(*labels, m.predict(x.view()).unwrap());
    let d = m.transform(x.view()).unwrap();
    assert_eq!(d.dim(), (x.nrows(), m.cluster_centers().unwrap().nrows()));
    let mut inertia = 0.;
    for (i, &label) in labels.iter().enumerate() {
        assert!(label >= 0 && (label as usize) < d.ncols());
        let min = d.row(i).iter().copied().fold(f64::INFINITY, f64::min);
        close(d[[i, label as usize]], min, 1e-10);
        inertia += min * min;
    }
    close(inertia, m.inertia().unwrap(), 1e-9 * (1. + inertia));
}

#[test]
fn sklearn_toy_fixture_unweighted() {
    let x = array![[0., 0.], [0.5, 0.], [0.5, 1.], [1., 1.]];
    let mut m = KMeans::new().n_clusters(2).n_init(20).random_state(42);
    m.fit(x.view()).unwrap();
    close(m.inertia().unwrap(), 0.25, 1e-12);
    let c = m.cluster_centers().unwrap();
    let lo = if c[[0, 1]] < c[[1, 1]] { 0 } else { 1 };
    close(c[[lo, 0]], 0.25, 1e-12);
    close(c[[lo, 1]], 0., 1e-12);
    close(c[[1 - lo, 0]], 0.75, 1e-12);
    close(c[[1 - lo, 1]], 1., 1e-12);
    assert_consistent(&m, &x);
}

#[test]
fn known_centers_inertia_and_out_of_sample_distances() {
    let x = array![[-2., 0.], [0., 0.], [10., 0.], [12., 0.]];
    let mut m = KMeans::new().n_clusters(2).random_state(2);
    let labels = m.fit_predict(x.view()).unwrap();
    assert_eq!(&labels, m.labels().unwrap());
    close(m.inertia().unwrap(), 4., 1e-12);
    let q: Array2<f64> = array![[-1., 3.], [11., 4.], [5., 0.]];
    let distances = m.transform(q.view()).unwrap();
    let c = m.cluster_centers().unwrap();
    for j in 0..2 {
        for i in 0..3 {
            close(
                distances[[i, j]],
                (q[[i, 0]] - c[[j, 0]]).hypot(q[[i, 1]]),
                1e-12,
            );
        }
    }
    // The midpoint is tied, so choose the first center deterministically.
    assert_eq!(m.predict(q.view()).unwrap()[2], 0);
    assert_consistent(&m, &x);
}

#[test]
fn singleton_duplicate_points_and_more_centers_than_unique_points() {
    for x in [
        array![[3., 4.]],
        Array2::from_elem((8, 2), 7.),
        array![[0.], [0.], [1.], [1.], [1.]],
    ] {
        for k in 1..=x.nrows() {
            let mut m = KMeans::new().n_clusters(k).random_state(17);
            m.fit(x.view()).unwrap();
            assert!(m.cluster_centers().unwrap().iter().all(|v| v.is_finite()));
            assert_consistent(&m, &x);
            if k >= 2 || x.nrows() == 1 {
                close(m.inertia().unwrap(), 0., 1e-12);
            }
        }
    }
}

#[test]
fn finite_centers_despite_large_constant_and_small_scale() {
    let mut constant = KMeans::new().n_clusters(1);
    constant
        .fit(Array2::from_elem((8, 2), 1e308).view())
        .unwrap();
    close(constant.inertia().unwrap(), 0., 0.);
    assert!(
        constant
            .cluster_centers()
            .unwrap()
            .iter()
            .all(|&v| v == 1e308)
    );
    for scale in [1e-150, 1e-12, 1., 1e12, 1e150] {
        let x = array![[-2. * scale], [0.], [10. * scale], [12. * scale]];
        let mut m = KMeans::new().n_clusters(2).tol(0.).random_state(2);
        m.fit(x.view()).unwrap();
        close(m.inertia().unwrap() / (scale * scale), 4., 1e-8);
    }
}

#[test]
fn one_iteration_still_has_consistent_labels_and_inertia() {
    let x = array![[0.], [1.], [2.], [4.], [9.], [13.], [20.]];
    let mut m = KMeans::new().n_clusters(3).max_iter(1).n_init(1);
    m.fit(x.view()).unwrap();
    assert_eq!(m.n_iter(), Some(1));
    assert_consistent(&m, &x);
}

#[test]
fn deterministic_seed_and_restarts_do_not_worsen_objective() {
    let x = Array2::from_shape_fn((40, 3), |(i, j)| ((i * 17 + j * 31) % 43) as f64);
    let mut a = KMeans::new().n_clusters(4).n_init(1).random_state(7);
    let mut b = a.clone();
    a.fit(x.view()).unwrap();
    b.fit(x.view()).unwrap();
    assert_eq!(a.cluster_centers(), b.cluster_centers());
    assert_eq!(a.labels(), b.labels());
    assert_eq!(a.inertia(), b.inertia());
    let mut many = KMeans::new().n_clusters(4).n_init(8).random_state(7);
    many.fit(x.view()).unwrap();
    assert!(many.inertia().unwrap() <= a.inertia().unwrap() + 1e-10);
}

#[test]
fn validation_and_failed_fit_preserves_previous_state() {
    let x = array![[0., 0.], [1., 1.], [2., 2.]];
    for mut m in [
        KMeans::new().n_clusters(0),
        KMeans::new().n_clusters(4),
        KMeans::new().n_clusters(2).n_init(0),
        KMeans::new().n_clusters(2).max_iter(0),
        KMeans::new().n_clusters(2).tol(-1.),
        KMeans::new().n_clusters(2).tol(f64::NAN),
        KMeans::new().n_clusters(2).tol(f64::INFINITY),
    ] {
        assert!(m.fit(x.view()).is_err());
    }
    let mut m = KMeans::new().n_clusters(2);
    assert!(m.predict(x.view()).is_err());
    assert!(m.transform(x.view()).is_err());
    for bad in [
        Array2::zeros((0, 2)),
        Array2::zeros((3, 0)),
        array![[f64::NAN], [0.]],
        array![[0.], [f64::INFINITY]],
    ] {
        assert!(m.fit(bad.view()).is_err());
    }
    m.fit(x.view()).unwrap();
    let centers = m.cluster_centers().unwrap().clone();
    assert!(m.fit(array![[f64::NAN, 0.], [1., 0.]].view()).is_err());
    assert_eq!(m.cluster_centers().unwrap(), &centers);
    assert!(m.predict(array![[0.]].view()).is_err());
    assert!(m.transform(array![[f64::NAN, 0.]].view()).is_err());
    assert_eq!(m.predict(Array2::zeros((0, 2)).view()).unwrap().len(), 0);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(40))]
    #[test]
    fn single_cluster_is_mean_and_total_scatter(values in prop::collection::vec(-100i32..100,2..35), shift in -50i32..50) {
        let x=Array2::from_shape_vec((values.len(),1),values.iter().map(|&v|v as f64).collect()).unwrap();
        let mean=x.sum()/x.len() as f64;
        let mut m=KMeans::new().n_clusters(1);
        m.fit(x.view()).unwrap();
        close(m.cluster_centers().unwrap()[[0,0]],mean,1e-10);
        close(m.inertia().unwrap(),x.iter().map(|v|(v-mean).powi(2)).sum(),1e-7);
        let y=x.mapv(|v|-3.*v+shift as f64);
        let mut other=KMeans::new().n_clusters(1);
        other.fit(y.view()).unwrap();
        close(other.inertia().unwrap(),9.*m.inertia().unwrap(),1e-6);
    }
    #[test]
    fn arbitrary_data_has_consistent_finite_outputs(values in prop::collection::vec((-100i32..100,-100i32..100),3..35),seed in 0u64..100) {
        let x=Array2::from_shape_fn((values.len(),2),|(i,j)|if j==0 {values[i].0 as f64} else {values[i].1 as f64});
        let mut m=KMeans::new().n_clusters(3).n_init(2).random_state(seed);
        m.fit(x.view()).unwrap();
        assert_consistent(&m,&x);
        prop_assert!(m.inertia().unwrap().is_finite() && m.inertia().unwrap()>=0.);
        prop_assert!((1..=300).contains(&m.n_iter().unwrap()));
    }
}

#[test]
fn large_offset_preserves_small_but_representable_variation() {
    let x = array![[1e16], [1e16 + 2.], [1e16 + 4.]];
    let mut m = KMeans::new().n_clusters(1);
    m.fit(x.view()).unwrap();
    assert_eq!(m.cluster_centers().unwrap()[[0, 0]], 1e16 + 2.);
    assert_eq!(m.inertia(), Some(8.));
}

#[test]
fn rigid_transform_and_row_permutation_preserve_separated_partition() {
    let x = array![[-2., 1.], [0., 1.], [10., 1.], [12., 1.]];
    let mut base = KMeans::new().n_clusters(2).n_init(20);
    base.fit(x.view()).unwrap();
    let order = [2, 0, 3, 1];
    // Quarter-turn rotation, translation, and sample permutation.
    let y = Array2::from_shape_fn((4, 2), |(i, j)| {
        if j == 0 {
            100. - x[[order[i], 1]]
        } else {
            -30. + x[[order[i], 0]]
        }
    });
    let mut transformed = KMeans::new().n_clusters(2).n_init(20);
    transformed.fit(y.view()).unwrap();
    close(
        base.inertia().unwrap(),
        transformed.inertia().unwrap(),
        1e-12,
    );
    for i in 0..4 {
        for j in 0..4 {
            assert_eq!(
                base.labels().unwrap()[order[i]] == base.labels().unwrap()[order[j]],
                transformed.labels().unwrap()[i] == transformed.labels().unwrap()[j]
            );
        }
    }
}

// Fixed-initialisation references from scikit-learn 1.9.1, generated with
// `uv run --with scikit-learn==1.9.1 --with numpy python -I gen.py` where gen.py runs
// `KMeans(3, init=C, n_init=1, max_iter=it, tol=1e-4, algorithm="lloyd").fit(X)`
// for it in (1, 2, 300) on the X and C below.
fn init_data() -> (Array2<f64>, Array2<f64>) {
    let x = array![
        [0., 0.],
        [1., 0.5],
        [0.5, 1.2],
        [5., 5.],
        [6., 5.5],
        [5.5, 6.5],
        [0., 6.],
        [1., 7.],
        [-0.5, 6.5],
        [3., 3.]
    ];
    let c = array![[0., 0.], [1., 1.], [6., 6.]];
    (x, c)
}

#[test]
fn init_centers_matches_sklearn_lloyd_trace() {
    let (x, c) = init_data();
    // (max_iter, centers, labels, inertia, n_iter)
    type Case = (usize, Array2<f64>, [i32; 10], f64, usize);
    let cases: [Case; 3] = [
        (
            1,
            array![[0., 0.], [0.7999999999999998, 3.44], [4.375, 6.]],
            [0, 0, 0, 2, 2, 2, 1, 2, 1, 1],
            44.408300000000004,
            1,
        ),
        (
            2,
            array![
                [0.5000000000000002, 0.5666666666666669],
                [0.8333333333333335, 5.166666666666666],
                [4.375, 6.]
            ],
            [0, 0, 0, 2, 2, 2, 1, 1, 1, 1],
            24.745763888888888,
            2,
        ),
        (
            300,
            array![
                [0.5000000000000002, 0.5666666666666669],
                [0.875, 5.625],
                [5.5, 5.666666666666666]
            ],
            [0, 0, 0, 2, 2, 2, 1, 1, 1, 1],
            19.76833333333333,
            4,
        ),
    ];
    for (max_iter, centers, labels, inertia, n_iter) in cases {
        let mut m = KMeans::new()
            .n_clusters(3)
            .n_init(1)
            .max_iter(max_iter)
            .init_centers(c.clone());
        m.fit(x.view()).unwrap();
        let got = m.cluster_centers().unwrap();
        for (a, b) in got.iter().zip(centers.iter()) {
            close(*a, *b, 1e-12);
        }
        assert_eq!(m.labels().unwrap().to_vec(), labels.to_vec());
        close(m.inertia().unwrap(), inertia, 1e-10);
        assert_eq!(m.n_iter(), Some(n_iter));
        assert_consistent(&m, &x);
    }
}

#[test]
fn init_centers_runs_once_and_ignores_n_init_and_seed() {
    let (x, c) = init_data();
    let fit = |n_init, seed| {
        let mut m = KMeans::new()
            .n_clusters(3)
            .n_init(n_init)
            .random_state(seed)
            .init_centers(c.clone());
        m.fit(x.view()).unwrap();
        (m.cluster_centers().unwrap().clone(), m.n_iter())
    };
    let base = fit(1, 0);
    assert_eq!(fit(10, 0), base);
    assert_eq!(fit(10, 7), base);
}

#[test]
fn init_centers_validation() {
    let (x, _) = init_data();
    let bad = [
        array![[0., 0.], [1., 1.]],
        array![[0., 0., 0.], [1., 1., 1.], [2., 2., 2.]],
        array![[0., 0.], [1., f64::NAN], [2., 2.]],
        array![[0., 0.], [1., f64::INFINITY], [2., 2.]],
    ];
    for centers in bad {
        let mut m = KMeans::new().n_clusters(3).init_centers(centers);
        assert!(matches!(
            m.fit(x.view()),
            Err(raso::cluster::ClusterError::InvalidParameter(_))
        ));
    }
    let mut m = KMeans::new()
        .n_clusters(3)
        .n_init(0)
        .init_centers(init_data().1);
    assert!(m.fit(x.view()).is_err());
}

#[test]
fn init_centers_survive_offset_and_scale_normalization() {
    let (x, c) = init_data();
    let (shift, scale) = (1e6, 1e-3);
    let xt = x.mapv(|v| v * scale + shift);
    let ct = c.mapv(|v| v * scale + shift);
    let mut a = KMeans::new().n_clusters(3).init_centers(c);
    a.fit(x.view()).unwrap();
    let mut b = KMeans::new().n_clusters(3).init_centers(ct);
    b.fit(xt.view()).unwrap();
    assert_eq!(a.labels(), b.labels());
    for (p, q) in a
        .cluster_centers()
        .unwrap()
        .iter()
        .zip(b.cluster_centers().unwrap())
    {
        close(p * scale + shift, *q, 1e-9);
    }
}
