use ndarray::array;
use raso::cluster::DistanceMetric;

#[test]
fn stable_distances_and_zero_cosine_convention() {
    let zero = array![0., 0.];
    let x = array![3., 4.];
    assert_eq!(
        DistanceMetric::Euclidean
            .distance(zero.view(), x.view())
            .unwrap(),
        5.
    );
    assert_eq!(
        DistanceMetric::Manhattan
            .distance(zero.view(), x.view())
            .unwrap(),
        7.
    );
    assert_eq!(
        DistanceMetric::Cosine
            .distance(zero.view(), x.view())
            .unwrap(),
        1.
    );
    assert_eq!(
        DistanceMetric::Cosine
            .distance(zero.view(), zero.view())
            .unwrap(),
        0.
    );
    for scale in [1e-200, 1e200] {
        let y = &x * scale;
        let distance = DistanceMetric::Euclidean
            .distance(zero.view(), y.view())
            .unwrap();
        assert!((distance / scale - 5.).abs() < 1e-12);
        assert!(
            DistanceMetric::Cosine
                .distance(x.view(), y.view())
                .unwrap()
                .abs()
                < 1e-14
        );
    }
}

#[test]
fn invalid_or_unrepresentable_distances_fail() {
    let a = array![f64::MAX];
    let b = array![-f64::MAX];
    assert!(
        DistanceMetric::Euclidean
            .distance(a.view(), b.view())
            .is_err()
    );
    let short = array![1.];
    let long = array![1., 2.];
    assert!(
        DistanceMetric::Manhattan
            .distance(short.view(), long.view())
            .is_err()
    );
    let nan = array![f64::NAN];
    assert!(
        DistanceMetric::Cosine
            .distance(nan.view(), short.view())
            .is_err()
    );
}
