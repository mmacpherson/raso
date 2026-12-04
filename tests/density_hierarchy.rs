//! Independent analytical fixtures, checked against scikit-learn 1.9.1.
use ndarray::{Array1, Array2, array};
use proptest::prelude::*;
use raso::cluster::{Agglomerative, Dbscan, DistanceMetric, Linkage};

fn partition(a: &Array1<i32>, b: &[i32]) {
    assert_eq!(a.len(), b.len());
    for i in 0..a.len() {
        assert_eq!(a[i] == -1, b[i] == -1);
        for j in 0..a.len() {
            assert_eq!(a[i] == a[j], b[i] == b[j]);
        }
    }
}

#[test]
fn dbscan_closed_radius_counts_self_and_recovers_early_noise() {
    let x = array![[0.], [1.], [2.], [10.]];
    let db = Dbscan::new().eps(1.).min_samples(3);
    partition(&db.fit_predict(x.view()).unwrap(), &[0, 0, 0, -1]);
    let db = db.fit(x.view()).unwrap();
    assert_eq!(db.core_sample_indices(), &array![1usize]);
    let singleton = Dbscan::new().min_samples(1);
    assert_eq!(
        singleton.fit_predict(array![[7.]].view()).unwrap(),
        array![0]
    );
    let singleton = singleton.fit(array![[7.]].view()).unwrap();
    assert_eq!(singleton.core_sample_indices(), &array![0usize]);
    assert_eq!(
        Dbscan::new()
            .min_samples(2)
            .fit_predict(array![[7.]].view())
            .unwrap(),
        array![-1]
    );
}

#[test]
fn dbscan_shared_border_goes_to_first_discovered_cluster() {
    let x = array![
        [-1.9],
        [-1.8],
        [-1.7],
        [-1.0],
        [0.],
        [1.],
        [1.7],
        [1.8],
        [1.9]
    ];
    let db = Dbscan::new().eps(1.).min_samples(4);
    assert_eq!(
        db.fit_predict(x.view()).unwrap(),
        array![0, 0, 0, 0, 0, 1, 1, 1, 1]
    );
    let db = db.fit(x.view()).unwrap();
    assert_eq!(
        db.core_sample_indices(),
        &array![0usize, 1, 2, 3, 5, 6, 7, 8]
    );
}

#[test]
fn dbscan_metric_and_duplicate_fixtures() {
    let x = array![[0., 0.], [0.6, 0.6], [10., 10.]];
    partition(
        &Dbscan::new()
            .eps(1.)
            .min_samples(2)
            .fit_predict(x.view())
            .unwrap(),
        &[0, 0, -1],
    );
    assert_eq!(
        Dbscan::new()
            .eps(1.)
            .min_samples(2)
            .metric(DistanceMetric::Manhattan)
            .fit_predict(x.view())
            .unwrap(),
        array![-1, -1, -1]
    );
    let x = array![[1., 0.], [2., 0.], [-1., 0.], [0., 0.], [0., 0.]];
    partition(
        &Dbscan::new()
            .eps(0.01)
            .min_samples(2)
            .metric(DistanceMetric::Cosine)
            .fit_predict(x.view())
            .unwrap(),
        &[0, 0, -1, 1, 1],
    );
    for metric in [
        DistanceMetric::Euclidean,
        DistanceMetric::Manhattan,
        DistanceMetric::Cosine,
    ] {
        let db = Dbscan::new().eps(0.01).min_samples(3).metric(metric);
        assert_eq!(
            db.fit_predict(Array2::zeros((4, 2)).view()).unwrap(),
            array![0, 0, 0, 0]
        );
        let db = db.fit(Array2::zeros((4, 2)).view()).unwrap();
        assert_eq!(db.core_sample_indices().len(), 4);
    }
}

#[test]
fn hierarchy_analytical_full_tree_and_ward_height_convention() {
    let x = array![[0.], [1.], [4.], [10.]];
    for (linkage, expected) in [
        (Linkage::Single, [1., 3., 6.]),
        (Linkage::Complete, [1., 4., 10.]),
        (Linkage::Average, [1., 3.5, 25. / 3.]),
        (
            Linkage::Ward,
            [1., (49f64 / 3.).sqrt(), (625f64 / 6.).sqrt()],
        ),
    ] {
        let model = Agglomerative::new().n_clusters(2).linkage(linkage);
        partition(&model.fit_predict(x.view()).unwrap(), &[0, 0, 0, 1]);
        let model = model.fit(x.view()).unwrap();
        let children = model.children();
        assert_eq!(children.dim(), (3, 2));
        for (i, pair) in [[0, 1], [2, 4], [3, 5]].iter().enumerate() {
            let mut actual = [children[[i, 0]], children[[i, 1]]];
            actual.sort();
            assert_eq!(actual, *pair);
        }
        for (actual, expected) in model.distances().iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-12);
        }
    }
}

#[test]
fn hierarchy_all_metrics_reference_heights() {
    let x = array![[1., 0.], [2., 1.], [0., 2.], [-1., 1.]];
    for (metric, linkage, expected) in [
        (
            DistanceMetric::Euclidean,
            Linkage::Single,
            [2f64.sqrt(), 2f64.sqrt(), 5f64.sqrt()],
        ),
        (
            DistanceMetric::Euclidean,
            Linkage::Complete,
            [2f64.sqrt(), 2f64.sqrt(), 3.],
        ),
        (
            DistanceMetric::Euclidean,
            Linkage::Average,
            [2f64.sqrt(), 2f64.sqrt(), 2.4270509831248424],
        ),
        (DistanceMetric::Manhattan, Linkage::Single, [2., 2., 3.]),
        (DistanceMetric::Manhattan, Linkage::Complete, [2., 2., 3.]),
        (DistanceMetric::Manhattan, Linkage::Average, [2., 2., 3.]),
        (
            DistanceMetric::Cosine,
            Linkage::Single,
            [0.10557280900008414, 0.29289321881345254, 0.5527864045000421],
        ),
        (
            DistanceMetric::Cosine,
            Linkage::Complete,
            [0.10557280900008414, 0.29289321881345254, 1.7071067811865475],
        ),
        (
            DistanceMetric::Cosine,
            Linkage::Average,
            [0.10557280900008414, 0.29289321881345254, 1.144030237925857],
        ),
    ] {
        let model = Agglomerative::new()
            .n_clusters(2)
            .linkage(linkage)
            .metric(metric);
        partition(&model.fit_predict(x.view()).unwrap(), &[0, 0, 1, 1]);
        let model = model.fit(x.view()).unwrap();
        for (actual, expected) in model.distances().iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-12);
        }
    }
}

#[test]
fn hierarchy_singleton_duplicates_and_ties() {
    let singleton = Agglomerative::new().n_clusters(1);
    assert_eq!(
        singleton.fit_predict(array![[3., 2.]].view()).unwrap(),
        array![0]
    );
    let singleton = singleton.fit(array![[3., 2.]].view()).unwrap();
    assert_eq!(singleton.children().dim(), (0, 2));
    assert!(singleton.distances().is_empty());
    for linkage in [
        Linkage::Single,
        Linkage::Complete,
        Linkage::Average,
        Linkage::Ward,
    ] {
        let x = Array2::zeros((5, 2));
        let a = Agglomerative::new().n_clusters(3).linkage(linkage);
        let labels = a.fit_predict(x.view()).unwrap();
        let a = a.fit(x.view()).unwrap();
        let mut unique = labels.to_vec();
        unique.sort();
        unique.dedup();
        assert_eq!(unique.len(), 3);
        assert!(a.distances().iter().all(|&d| d == 0.));
        let b = Agglomerative::new().n_clusters(3).linkage(linkage);
        assert_eq!(labels, b.fit_predict(x.view()).unwrap());
        let b = b.fit(x.view()).unwrap();
        assert_eq!(a.children(), b.children());
    }
}

#[test]
fn hierarchy_extreme_representable_scales() {
    for scale in [1e-155, 1e155] {
        let x = array![[0.], [scale], [4. * scale], [10. * scale]];
        for linkage in [
            Linkage::Single,
            Linkage::Complete,
            Linkage::Average,
            Linkage::Ward,
        ] {
            let model = Agglomerative::new().n_clusters(2).linkage(linkage);
            partition(&model.fit_predict(x.view()).unwrap(), &[0, 0, 0, 1]);
            let model = model.fit(x.view()).unwrap();
            assert!(model.distances().iter().all(|d| d.is_finite() && *d > 0.));
            assert!((model.distances()[0] / scale - 1.).abs() < 1e-12);
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]
    #[test]
    fn dbscan_translation_reflection_scaling(values in prop::collection::vec(-100i32..100,1..25), offset in -100i32..100, scale in 1i32..10) {
        let x = Array2::from_shape_vec((values.len(),1),values.iter().map(|&v|v as f64).collect()).unwrap();
        let y = x.mapv(|v|(-v+offset as f64)*scale as f64);
        let a = Dbscan::new().eps(5.).min_samples(3).fit_predict(x.view()).unwrap();
        let b = Dbscan::new().eps(5.*scale as f64).min_samples(3).fit_predict(y.view()).unwrap();
        prop_assert_eq!(a,b);
    }
    #[test]
    fn hierarchy_tree_structure_and_exact_cut(values in prop::collection::vec(-100i32..100,2..18), requested in 1usize..18) {
        let n=values.len(); let k=requested.min(n);
        let x=Array2::from_shape_vec((n,1),values.iter().map(|&v|v as f64).collect()).unwrap();
        for linkage in [Linkage::Single,Linkage::Complete,Linkage::Average,Linkage::Ward] {
            let model=Agglomerative::new().n_clusters(k).linkage(linkage);
            let labels=model.fit_predict(x.view()).unwrap();
            let model = model.fit(x.view()).unwrap();
            let mut unique=labels.to_vec();unique.sort();unique.dedup();prop_assert_eq!(unique.len(),k);
            let mut active=vec![true;2*n-1];
            for (i,row) in model.children().rows().into_iter().enumerate() {
                prop_assert!(row[0]<n+i && row[1]<n+i && row[0]!=row[1]);
                prop_assert!(active[row[0]] && active[row[1]]);active[row[0]]=false;active[row[1]]=false;
            }
            let heights=model.distances();
            prop_assert_eq!(heights.len(),n-1);
            prop_assert!(heights.iter().all(|d| d.is_finite() && *d>=0.));
            for i in 1..heights.len() {prop_assert!(heights[i]+1e-10>=heights[i-1]);}
        }
    }
}

#[test]
fn euclidean_rotation_and_permutation_preserve_partitions() {
    let x = array![[0., 0.], [0.1, 0.2], [3., 2.], [3.4, 2.1], [10., 7.]];
    let rotated = Array2::from_shape_fn(
        x.dim(),
        |(i, j)| if j == 0 { -x[[i, 1]] } else { x[[i, 0]] },
    );
    let order = [4usize, 2, 0, 3, 1];
    let shuffled = Array2::from_shape_fn(x.dim(), |(i, j)| x[[order[i], j]]);
    let labels = Dbscan::new()
        .eps(0.5)
        .min_samples(2)
        .fit_predict(x.view())
        .unwrap();
    partition(
        &Dbscan::new()
            .eps(0.5)
            .min_samples(2)
            .fit_predict(rotated.view())
            .unwrap(),
        labels.as_slice().unwrap(),
    );
    let expected: Vec<_> = order.iter().map(|&i| labels[i]).collect();
    partition(
        &Dbscan::new()
            .eps(0.5)
            .min_samples(2)
            .fit_predict(shuffled.view())
            .unwrap(),
        &expected,
    );
    for linkage in [
        Linkage::Single,
        Linkage::Complete,
        Linkage::Average,
        Linkage::Ward,
    ] {
        let labels = Agglomerative::new()
            .n_clusters(3)
            .linkage(linkage)
            .fit_predict(x.view())
            .unwrap();
        partition(
            &Agglomerative::new()
                .n_clusters(3)
                .linkage(linkage)
                .fit_predict(rotated.view())
                .unwrap(),
            labels.as_slice().unwrap(),
        );
        let expected: Vec<_> = order.iter().map(|&i| labels[i]).collect();
        partition(
            &Agglomerative::new()
                .n_clusters(3)
                .linkage(linkage)
                .fit_predict(shuffled.view())
                .unwrap(),
            &expected,
        );
    }
}

// BATCH 2 PENDING: awaiting replacement by Sonnet; see the commit message and
// the PR's pending list. Do not merge while this block exists.
/*
#[test]
fn density_and_hierarchy_reject_invalid_inputs() {
    let good = array![[0., 1.], [1., 2.]];
    for eps in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(Dbscan::new().eps(eps).fit(good.view()).is_err());
    }
    assert!(Dbscan::new().min_samples(0).fit(good.view()).is_err());
    for k in [0, 3] {
        assert!(Agglomerative::new().n_clusters(k).fit(good.view()).is_err());
    }
    for metric in [DistanceMetric::Cosine, DistanceMetric::Manhattan] {
        assert!(
            Agglomerative::new()
                .linkage(Linkage::Ward)
                .metric(metric)
                .fit(good.view())
                .is_err()
        );
    }
    for x in [
        Array2::zeros((0, 2)),
        Array2::zeros((2, 0)),
        array![[f64::NAN]],
        array![[f64::INFINITY]],
    ] {
        assert!(Dbscan::new().fit(x.view()).is_err());
        assert!(Agglomerative::new().n_clusters(1).fit(x.view()).is_err());
    }
    assert!(Dbscan::new().labels().is_none());
    assert!(Agglomerative::new().children().is_none());
}
*/
