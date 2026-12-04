//! Original tests guided by upstream PCA contracts; provenance in docs/tests-pca.md.
use ndarray::{Array2, Axis, array, s};
use proptest::prelude::*;
use raso::projection::pca::{Pca, PcaModel};

fn fixture() -> Array2<f64> {
    array![
        [2., 0., 1.],
        [0., 1., 2.],
        [3., 2., 0.],
        [4., -1., 2.],
        [-1., 3., 1.],
        [1., 2., 4.]
    ]
}

fn close(a: f64, b: f64, tolerance: f64) {
    assert!(
        (a - b).abs() <= tolerance * (1. + a.abs().max(b.abs())),
        "{a} != {b}"
    );
}

fn matrix_close(a: &Array2<f64>, b: &Array2<f64>, tolerance: f64) {
    assert_eq!(a.dim(), b.dim());
    for (&x, &y) in a.iter().zip(b.iter()) {
        close(x, y, tolerance);
    }
}

fn projector(model: &PcaModel) -> Array2<f64> {
    let c = model.components();
    c.t().dot(c)
}

fn error(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum()
}

#[test]
fn matches_independent_sklearn_full_svd_fixture() {
    let x = fixture();
    let model = Pca::new().n_components(3);
    let scores = model.fit_transform(x.view()).unwrap();
    let model = model.fit(x.view()).unwrap();
    let expected_variance = [4.867792135753573, 1.947786545551685, 0.7177546520280741];
    let expected_ratio = [0.6461670976664037, 0.25855573613517946, 0.09527716619841693];
    let expected_axes = array![
        [
            0.8169958798466211,
            -0.5705596022813941,
            -0.08354323765657547
        ],
        [
            -0.09946442687762819,
            -0.2821426373387822,
            0.9542024732631025
        ],
        [0.5680004930451651, 0.7712699089423973, 0.28725975607529064]
    ];
    for (i, &mean) in [1.5, 7. / 6., 5. / 3.].iter().enumerate() {
        close(model.mean()[i], mean, 1e-11);
    }
    for i in 0..3 {
        close(model.explained_variance()[i], expected_variance[i], 1e-9);
        close(model.explained_variance_ratio()[i], expected_ratio[i], 1e-9);
        close(
            model.components().row(i).dot(&expected_axes.row(i)).abs(),
            1.,
            1e-8,
        );
    }
    matrix_close(&scores, &model.transform(x.view()).unwrap(), 1e-10);
}

#[test]
fn sample_variance_uses_n_minus_one_without_feature_scaling() {
    let x = array![[3., 0.], [-3., 0.], [0., 1.], [0., -1.]];
    let model = Pca::new().n_components(2);
    let scores = model.fit_transform(x.view()).unwrap();
    let model = model.fit(x.view()).unwrap();
    close(model.explained_variance()[0], 6., 1e-12);
    close(model.explained_variance()[1], 2. / 3., 1e-12);
    close(model.explained_variance_ratio()[0], 0.9, 1e-12);
    for column in scores.columns() {
        close(column.sum(), 0., 1e-12);
    }
}

#[test]
fn full_reconstruction_and_score_covariance() {
    let x = fixture();
    let model = Pca::new().n_components(3);
    let scores = model.fit_transform(x.view()).unwrap();
    let model = model.fit(x.view()).unwrap();
    matrix_close(&model.inverse_transform(scores.view()).unwrap(), &x, 1e-9);
    let covariance = scores.t().dot(&scores) / (x.nrows() - 1) as f64;
    for i in 0..3 {
        for j in 0..3 {
            close(
                covariance[[i, j]],
                if i == j {
                    model.explained_variance()[i]
                } else {
                    0.
                },
                1e-9,
            );
        }
    }
}

#[test]
fn truncated_reconstruction_error_equals_discarded_variance() {
    let x = fixture();
    let full = Pca::new().n_components(3);
    let full = full.fit(x.view()).unwrap();
    let mut previous = f64::INFINITY;
    for k in 1..=3 {
        let model = Pca::new().n_components(k);
        let scores = model.fit_transform(x.view()).unwrap();
        let model = model.fit(x.view()).unwrap();
        let reconstruction = model.inverse_transform(scores.view()).unwrap();
        let residual = error(&x, &reconstruction);
        let expected =
            full.explained_variance().iter().skip(k).sum::<f64>() * (x.nrows() - 1) as f64;
        close(residual, expected, 1e-8);
        assert!(residual <= previous + 1e-8);
        previous = residual;
        close(
            model.explained_variance_ratio().sum(),
            full.explained_variance_ratio().iter().take(k).sum(),
            1e-9,
        );
    }
}

#[test]
fn held_out_transform_uses_training_mean() {
    let x = fixture();
    let query = array![[10., -3., 7.], [-1., 5., 8.]];
    let model = Pca::new().n_components(2);
    let model = model.fit(x.view()).unwrap();
    let expected = (&query - model.mean()).dot(&model.components().t());
    matrix_close(&model.transform(query.view()).unwrap(), &expected, 1e-10);
}

#[test]
fn rank_deficient_and_constant_columns_are_supported() {
    let x = array![[1., 2., 7.], [2., 4., 7.], [3., 6., 7.], [4., 8., 7.]];
    let model = Pca::new().n_components(3);
    let scores = model.fit_transform(x.view()).unwrap();
    let model = model.fit(x.view()).unwrap();
    close(model.explained_variance()[0], 25. / 3., 1e-9);
    for &v in model.explained_variance().iter().skip(1) {
        close(v, 0., 1e-9);
    }
    matrix_close(&model.inverse_transform(scores.view()).unwrap(), &x, 1e-8);
    matrix_close(
        &model.components().dot(&model.components().t()),
        &Array2::eye(3),
        1e-8,
    );
}

#[test]
fn constant_data_has_zero_finite_variance_and_reconstructs_mean() {
    let x = Array2::from_elem((5, 3), 7.);
    let model = Pca::new().n_components(3);
    let scores = model.fit_transform(x.view()).unwrap();
    let model = model.fit(x.view()).unwrap();
    assert!(scores.iter().all(|v| v.abs() < 1e-12));
    assert!(model.explained_variance().iter().all(|&v| v == 0.));
    assert!(model.explained_variance_ratio().iter().all(|&v| v == 0.));
    matrix_close(&model.inverse_transform(scores.view()).unwrap(), &x, 1e-12);
}

#[test]
fn wide_data_retains_centered_rank_and_reconstructs() {
    let x = array![
        [1., 2., 3., 4., 5.],
        [3., 1., 6., 0., 2.],
        [2., 5., 1., 3., 4.]
    ];
    let model = Pca::new().n_components(3);
    let scores = model.fit_transform(x.view()).unwrap();
    let model = model.fit(x.view()).unwrap();
    assert_eq!(scores.dim(), (3, 3));
    close(model.explained_variance()[2], 0., 1e-8);
    matrix_close(&model.inverse_transform(scores.view()).unwrap(), &x, 1e-8);
}

#[test]
fn repeated_eigenvalues_preserve_subspace_not_an_arbitrary_axis() {
    let x = array![[1., 0., 0.], [-1., 0., 0.], [0., 1., 0.], [0., -1., 0.]];
    let model = Pca::new().n_components(2);
    let model = model.fit(x.view()).unwrap();
    matrix_close(
        &projector(&model),
        &array![[1., 0., 0.], [0., 1., 0.], [0., 0., 0.]],
        1e-9,
    );
}

#[test]
fn noncontiguous_views_match_owned_inputs_without_mutation() {
    let base = fixture();
    let view = base.slice(s![..;-1,..;-1]);
    let owned = view.to_owned();
    let before = base.clone();
    let a = Pca::new().n_components(2);
    let b = Pca::new().n_components(2);
    let a = a.fit(view).unwrap();
    let b = b.fit(owned.view()).unwrap();
    matrix_close(&projector(&a), &projector(&b), 1e-9);
    assert_eq!(base, before);
}

#[test]
fn zero_row_transform_preserves_output_shape() {
    let model = Pca::new().n_components(2);
    let model = model.fit(fixture().view()).unwrap();
    assert_eq!(
        model.transform(Array2::zeros((0, 3)).view()).unwrap().dim(),
        (0, 2)
    );
    assert_eq!(
        model
            .inverse_transform(Array2::zeros((0, 2)).view())
            .unwrap()
            .dim(),
        (0, 3)
    );
}

fn clouds() -> impl Strategy<Value = Array2<f64>> {
    prop::collection::vec((-20i32..20, -20i32..20, -20i32..20), 6..16).prop_map(|rows| {
        Array2::from_shape_vec(
            (rows.len(), 3),
            rows.into_iter()
                .flat_map(|(a, b, c)| [a as f64, b as f64, c as f64])
                .collect(),
        )
        .unwrap()
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(40))]
    #[test]
    fn variance_order_orthogonality_and_reconstruction(x in clouds()) {
        let p=Pca::new().n_components(3);
        let z=p.fit_transform(x.view()).unwrap();
        let p = p.fit(x.view()).unwrap();
        let v=p.explained_variance();
        prop_assert!(v.iter().all(|x| x.is_finite() && *x>=0.));
        prop_assert!(v[0]+1e-8>=v[1] && v[1]+1e-8>=v[2]);
        matrix_close(&p.components().dot(&p.components().t()),&Array2::eye(3),1e-8);
        matrix_close(&p.inverse_transform(z.view()).unwrap(),&x,1e-7);
        let centered=&x-&x.mean_axis(Axis(0)).unwrap();
        close(v.sum(),centered.iter().map(|x|x*x).sum::<f64>()/(x.nrows()-1) as f64,1e-8);
    }

    #[test]
    fn translation_rotation_reflection_and_permutation_preserve_spectrum(x in clouds(),offset in -100i32..100) {
        let rotation=array![[0.6,-0.8,0.],[0.8,0.6,0.],[0.,0.,-1.]];
        let changed=x.dot(&rotation)+offset as f64;
        let changed=changed.slice(s![..;-1,..]).to_owned();
        let a=Pca::new().n_components(3);
        let b=Pca::new().n_components(3);
        let a = a.fit(x.view()).unwrap(); let b = b.fit(changed.view()).unwrap();
        for (&u,&v) in a.explained_variance().iter().zip(b.explained_variance()) { close(u,v,1e-8); }
    }

    #[test]
    fn projected_gram_is_row_permutation_equivariant(x in clouds()) {
        let a=Pca::new().n_components(2);
        let z=a.fit_transform(x.view()).unwrap();
        let full=Pca::new().n_components(3); let full = full.fit(x.view()).unwrap();
        let v=full.explained_variance();
        prop_assume!(v[1]-v[2]>1e-6);
        let permuted=x.slice(s![..;-1,..]).to_owned();
        let zp=Pca::new().n_components(2).fit_transform(permuted.view()).unwrap();
        let zp=zp.slice(s![..;-1,..]).to_owned();
        matrix_close(&z.dot(&z.t()),&zp.dot(&zp.t()),1e-7);
    }
}

#[test]
fn eigensolver_is_relative_to_data_scale() {
    let x = fixture();
    let reference = Pca::new().n_components(2);
    let reference = reference.fit(x.view()).unwrap();
    for scale in [1e-100_f64, 1e-8, 1e8, 1e100] {
        let scaled = &x * scale;
        let model = Pca::new().n_components(2);
        let scores = model.fit_transform(scaled.view()).unwrap();
        let model = model.fit(scaled.view()).unwrap();
        assert!(scores.iter().all(|v| v.is_finite()));
        for (&actual, &expected) in model
            .explained_variance()
            .iter()
            .zip(reference.explained_variance())
        {
            close(actual / scale / scale, expected, 1e-8);
        }
        matrix_close(&projector(&model), &projector(&reference), 1e-8);
    }
}

#[test]
fn constant_feature_offsets_do_not_destroy_other_features_variance() {
    for offset in [1e200, -1e200, 1e-200, -1e-200] {
        let x = array![[offset, 0.], [offset, 1.], [offset, 2.]];
        let model = Pca::new().n_components(1);
        let scores = model.fit_transform(x.view()).unwrap();
        let model = model.fit(x.view()).unwrap();
        close(model.explained_variance()[0], 1., 1e-12);
        close(model.explained_variance_ratio()[0], 1., 1e-12);
        close(model.components()[[0, 0]], 0., 1e-12);
        close(model.components()[[0, 1]].abs(), 1., 1e-12);
        close(scores[[0, 0]].abs(), 1., 1e-12);
        close(scores[[1, 0]], 0., 1e-12);
        close(scores[[2, 0]].abs(), 1., 1e-12);
        assert_eq!(model.mean()[0], offset);
        matrix_close(&model.inverse_transform(scores.view()).unwrap(), &x, 1e-12);
    }
}

#[test]
fn unrepresentable_variance_is_an_error_even_with_finite_opposing_inputs() {
    let x = array![[f64::MAX], [-f64::MAX]];
    assert!(Pca::new().n_components(1).fit(x.view()).is_err());
}

#[test]
fn large_representable_translation_preserves_mean_and_covariance() {
    let x = array![[0., -1.], [2., 0.], [4., 1.]];
    let mut translated = x.clone();
    translated.column_mut(0).mapv_inplace(|v| v + 1e16);
    let reference = Pca::new().n_components(1);
    let scores = reference.fit_transform(x.view()).unwrap();
    let reference = reference.fit(x.view()).unwrap();
    let model = Pca::new().n_components(1);
    let translated_scores = model.fit_transform(translated.view()).unwrap();
    let model = model.fit(translated.view()).unwrap();
    assert_eq!(model.mean()[0], 1e16 + 2.);
    close(model.explained_variance()[0], 5., 1e-12);
    matrix_close(&projector(&model), &projector(&reference), 1e-12);
    matrix_close(
        &translated_scores.dot(&translated_scores.t()),
        &scores.dot(&scores.t()),
        1e-12,
    );
}

// BATCH 2 PENDING: awaiting replacement by Sonnet; see the commit message and
// the PR's pending list. Do not merge while this block exists.
/*
#[test]
fn invalid_training_and_transform_inputs_return_errors() {
    for x in [
        Array2::zeros((0, 3)),
        Array2::zeros((3, 0)),
        Array2::zeros((1, 3)),
    ] {
        assert!(Pca::new().n_components(1).fit(x.view()).is_err());
    }
    let x = fixture();
    for k in [0, 4] {
        assert!(Pca::new().n_components(k).fit(x.view()).is_err());
    }
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut bad = x.clone();
        bad[[0, 0]] = value;
        assert!(Pca::new().n_components(2).fit(bad.view()).is_err());
    }
    let mut model = Pca::new().n_components(2);
    assert!(model.transform(x.view()).is_err());
    assert!(model.inverse_transform(array![[0., 1.]].view()).is_err());
    model.fit(x.view()).unwrap();
    assert!(model.transform(Array2::zeros((2, 4)).view()).is_err());
    assert!(
        model
            .inverse_transform(Array2::zeros((2, 3)).view())
            .is_err()
    );
    assert!(model.transform(array![[f64::NAN, 0., 1.]].view()).is_err());
    assert!(
        model
            .inverse_transform(array![[f64::INFINITY, 0.]].view())
            .is_err()
    );
}
*/
