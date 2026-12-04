use ndarray::{Array2, array};
use proptest::prelude::*;
use raso::__internal::{PairKind, pair_objective_gradient, phase_weights};
use raso::projection::pacmap::Pacmap;

/// The rows of an `(m, 2)` pair array as `[i, j]` pairs, the layout the
/// assertions below were written against.
trait PairList {
    fn list(&self) -> Vec<[usize; 2]>;
}
impl PairList for ndarray::Array2<usize> {
    fn list(&self) -> Vec<[usize; 2]> {
        self.rows().into_iter().map(|r| [r[0], r[1]]).collect()
    }
}

fn cloud(n: usize) -> Array2<f64> {
    Array2::from_shape_fn((n, 3), |(i, j)| ((i * (j + 3) + j * j) as f64).sin())
}
fn fast() -> Pacmap {
    Pacmap::new()
        .n_neighbors(3)
        .num_iters([10, 10, 20])
        .random_state(42)
}

#[test]
fn original_three_phase_weight_schedule() {
    assert_eq!(phase_weights(0, [100, 100, 250]), [2.0, 1000.0, 1.0]);
    assert_eq!(phase_weights(50, [100, 100, 250]), [2.0, 501.5, 1.0]);
    assert_eq!(phase_weights(100, [100, 100, 250]), [3.0, 3.0, 1.0]);
    assert_eq!(phase_weights(199, [100, 100, 250]), [3.0, 3.0, 1.0]);
    assert_eq!(phase_weights(200, [100, 100, 250]), [1.0, 0.0, 1.0]);
    assert_eq!(phase_weights(0, [0, 0, 10]), [1.0, 0.0, 1.0]);
}

#[test]
fn pair_loss_and_gradient_match_paper_constants() {
    // For squared separation=4, the paper's d_ij = 1+4 = 5.
    for (kind, loss, multiplier) in [
        (PairKind::Neighbor, 5.0 / 15.0, 20.0 / 225.0),
        (
            PairKind::MidNear,
            5.0 / 10005.0,
            20000.0 / 10005.0_f64.powi(2),
        ),
        (PairKind::Further, 1.0 / 6.0, -2.0 / 36.0),
    ] {
        let (l, m) = pair_objective_gradient(4.0, kind, 1.0);
        assert!((l - loss).abs() < 1e-14);
        assert!((m - multiplier).abs() < 1e-14);
    }
}

#[test]
fn finite_difference_gradient_for_each_pair_type() {
    for kind in [PairKind::Neighbor, PairKind::MidNear, PairKind::Further] {
        for x in [-3.0_f64, 0.2, 2.0] {
            let h = 1e-5;
            let (lp, _) = pair_objective_gradient((x + h).powi(2), kind, 3.7);
            let (lm, _) = pair_objective_gradient((x - h).powi(2), kind, 3.7);
            let (_, mult) = pair_objective_gradient(x * x, kind, 3.7);
            assert!(((lp - lm) / (2.0 * h) - mult * x).abs() < 1e-8);
        }
    }
}

#[test]
fn sampled_pairs_respect_classes_counts_and_seed() {
    let x = cloud(40);
    let a = fast();
    let a = a.fit(x.view()).unwrap();
    let b = fast();
    let b = b.fit(x.view()).unwrap();
    let p = a.pairs();
    assert_eq!(p, b.pairs());
    assert_eq!(p.neighbors().list().len(), 40 * 3);
    assert_eq!(p.mid_near().list().len(), 40 * 2);
    assert_eq!(p.further().list().len(), 40 * 6);
    for pairs in [
        &p.neighbors().list(),
        &p.mid_near().list(),
        &p.further().list(),
    ] {
        for &[i, j] in pairs {
            assert_ne!(i, j);
            assert!(i < 40 && j < 40);
        }
        for i in 0..40 {
            let mut js: Vec<_> = pairs.iter().filter(|p| p[0] == i).map(|p| p[1]).collect();
            let n = js.len();
            js.sort_unstable();
            js.dedup();
            assert_eq!(js.len(), n);
        }
    }
    for pair in &p.further().list() {
        assert!(!p.neighbors().list().contains(pair));
    }
}

#[test]
fn same_seed_reproduces_and_changed_seed_changes_embedding() {
    let x = cloud(20);
    let a = fast().fit_transform(x.view()).unwrap();
    let b = fast().fit_transform(x.view()).unwrap();
    let c = fast().random_state(9).fit_transform(x.view()).unwrap();
    assert_eq!(a, b);
    assert_ne!(a, c);
}

#[test]
fn fits_tiny_and_duplicate_inputs_without_sampling_loops() {
    for n in [2, 3, 5, 6, 7, 12] {
        let x = Array2::zeros((n, 2));
        let model = fast();
        let y = model.fit_transform(x.view()).unwrap();
        let model = model.fit(x.view()).unwrap();
        assert_eq!(y.dim(), (n, 2));
        assert!(y.iter().all(|v| v.is_finite()));
        for &[i, j] in &model.pairs().further().list() {
            assert_ne!(i, j);
        }
    }
}

#[test]
fn validates_inputs_and_optimizer_parameters() {
    let x = cloud(12);
    for shape in [(0, 2), (1, 2), (12, 0)] {
        assert!(fast().fit_transform(Array2::zeros(shape).view()).is_err());
    }
    assert!(fast().n_components(0).fit_transform(x.view()).is_err());
    assert!(fast().n_neighbors(0).fit_transform(x.view()).is_err());
    for bad in [f64::NAN, f64::INFINITY, -1.0, 0.0] {
        assert!(fast().learning_rate(bad).fit_transform(x.view()).is_err());
    }
    for bad in [f64::NAN, f64::INFINITY, -1.0] {
        assert!(fast().mn_ratio(bad).fit_transform(x.view()).is_err());
        assert!(fast().fp_ratio(bad).fit_transform(x.view()).is_err());
    }
    assert!(fast().num_iters([0, 0, 0]).fit_transform(x.view()).is_err());
    for bad in [f64::NAN, f64::INFINITY] {
        let mut z = x.clone();
        z[[0, 0]] = bad;
        assert!(fast().fit_transform(z.view()).is_err());
    }
}

#[test]
fn extreme_finite_inputs_keep_meaningful_pairs() {
    let x = array![[0.0], [1.0], [3.0], [7.0], [12.0], [19.0], [28.0], [39.0]];
    let base = fast();
    let base = base.fit(x.view()).unwrap();
    for scale in [1e-155, 1e-12, 1e12, 1e155] {
        let other = fast();
        let y = other.fit_transform((&x * scale).view()).unwrap();
        let other = other.fit((&x * scale).view()).unwrap();
        assert!(y.iter().all(|v| v.is_finite()));
        assert_eq!(base.pairs(), other.pairs());
    }
}

#[test]
fn diverging_optimizer_returns_error_instead_of_nan_embedding() {
    assert!(
        fast()
            .learning_rate(f64::MAX)
            .fit_transform(cloud(20).view())
            .is_err()
    );
}

#[test]
fn separates_three_clean_blobs() {
    let x = Array2::from_shape_fn((60, 3), |(i, j)| {
        (i / 20) as f64 * 12.0 + ((i * (j + 2)) as f64).sin() * 0.15
    });
    let y = Pacmap::new()
        .n_neighbors(8)
        .random_state(42)
        .fit_transform(x.view())
        .unwrap();
    let (mut within, mut between, mut nw, mut nb) = (0.0, 0.0, 0, 0);
    for i in 0..60 {
        for j in i + 1..60 {
            let d = ((y[[i, 0]] - y[[j, 0]]).powi(2) + (y[[i, 1]] - y[[j, 1]]).powi(2)).sqrt();
            if i / 20 == j / 20 {
                within += d;
                nw += 1;
            } else {
                between += d;
                nb += 1;
            }
        }
    }
    assert!(between / nb as f64 > 3.0 * within / nw as f64);
}

proptest! {
 #![proptest_config(ProptestConfig::with_cases(16))]
 #[test]
 fn translation_reflection_and_scale_preserve_pairs(seed in any::<u64>(), shift in -100.0f64..100.0, scale in 0.1f64..100.0) {
    let x=cloud(16);let changed=x.mapv(|v|-v*scale+shift);
    let a=fast().random_state(seed);let a = a.fit(x.view()).unwrap();
    let b=fast().random_state(seed);let b = b.fit(changed.view()).unwrap();
    prop_assert_eq!(a.pairs(),b.pairs());
 }
 #[test]
 fn random_small_clouds_stay_finite(v in prop::collection::vec((-5.0f64..5.0,-5.0f64..5.0),2..20), seed in any::<u64>()) {
    let x=Array2::from_shape_fn((v.len(),2),|(i,j)|if j==0 {v[i].0}else{v[i].1});
    let y=fast().random_state(seed).fit_transform(x.view()).unwrap();
    prop_assert_eq!(y.dim(),(v.len(),2));prop_assert!(y.iter().all(|v|v.is_finite()));
 }
}

#[test]
fn huge_constant_column_does_not_erase_small_feature_geometry() {
    let x = Array2::from_shape_fn((12, 1), |(i, _)| (i * i + i) as f64 * 1e-100);
    let augmented = Array2::from_shape_fn((12, 2), |(i, j)| if j == 0 { 1e308 } else { x[[i, 0]] });
    let a = fast();
    let a = a.fit(x.view()).unwrap();
    let b = fast();
    let b = b.fit(augmented.view()).unwrap();
    assert_eq!(a.pairs(), b.pairs());
}

#[test]
fn local_density_scaled_neighbor_fixture() {
    let x = array![[0.0], [1.0], [2.0], [3.0], [4.0], [10.0], [12.0], [20.0]];
    let model = fast().n_neighbors(2);
    let model = model.fit(x.view()).unwrap();
    // Independently evaluated d²/(sigma_i sigma_j), sigma = mean fourth-sixth
    // distances. Not ordinary kNN: point 10 selects point 20 ahead of point 4.
    assert_eq!(
        model.pairs().neighbors().list(),
        vec![
            [0, 1],
            [0, 2],
            [1, 0],
            [1, 2],
            [2, 1],
            [2, 3],
            [3, 2],
            [3, 4],
            [4, 3],
            [4, 2],
            [5, 6],
            [5, 7],
            [6, 5],
            [6, 7],
            [7, 6],
            [7, 5],
        ]
    );
}

#[test]
fn widely_separated_outlier_does_not_turn_distinct_neighbors_into_ties() {
    let x = array![
        [5e-200],
        [0.0],
        [4.9e-200],
        [1e-200],
        [2e-200],
        [3e-200],
        [4e-200],
        [6e-200],
        [1e100]
    ];
    let model = fast().n_neighbors(1);
    let model = model.fit(x.view()).unwrap();
    assert_eq!(model.pairs().neighbors().list()[0], [0, 2]);
}

#[test]
fn weighted_large_distance_attraction_loss_remains_finite() {
    for kind in [PairKind::Neighbor, PairKind::MidNear] {
        let (loss, mult) = pair_objective_gradient(1e308, kind, 2.0);
        assert!(loss.is_finite());
        assert!((loss - 2.0).abs() < 1e-14);
        assert!(mult.is_finite());
    }
}

#[test]
fn choosing_an_outlier_as_first_row_does_not_erase_local_geometry() {
    let x = array![
        [1e100],
        [5e-200],
        [0.0],
        [4.9e-200],
        [1e-200],
        [2e-200],
        [3e-200],
        [4e-200],
        [6e-200]
    ];
    let model = fast().n_neighbors(1);
    let model = model.fit(x.view()).unwrap();
    assert_eq!(model.pairs().neighbors().list()[1], [1, 3]);
}

#[test]
fn unrepresentable_distance_dynamic_range_returns_error_instead_of_false_ties() {
    let x = array![[0.0], [1e-200], [2e-200], [1e200]];
    assert!(fast().fit_transform(x.view()).is_err());
}

#[test]
fn embedding_shape_state_and_centering() {
    let x = cloud(15);
    let original = x.clone();
    for d in [1, 2, 4] {
        let params = fast().n_components(d);
        let y = params.fit_transform(x.view()).unwrap();
        let model = params.fit(x.view()).unwrap();
        assert_eq!(y.dim(), (15, d));
        assert_eq!(model.embedding(), &y);
        for c in y.columns() {
            assert!(c.sum().abs() < 1e-8);
        }
    }
    assert_eq!(x, original);
}
