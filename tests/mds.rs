//! Original tests of the classical (Torgerson/Gower) MDS contract.
//! Provenance and analytic fixture derivations: ../../../docs/tests-mds.md.
use ndarray::{Array2, ArrayView2, array, s};
use proptest::prelude::*;
use raso::projection::mds::Mds;

fn distances(data: ArrayView2<'_, f64>) -> Array2<f64> {
    let n = data.nrows();
    Array2::from_shape_fn((n, n), |(i, j)| {
        data.row(i)
            .iter()
            .zip(data.row(j))
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt()
    })
}

fn assert_close(actual: ArrayView2<'_, f64>, expected: ArrayView2<'_, f64>, tol: f64) {
    assert_eq!(actual.dim(), expected.dim());
    for (a, b) in actual.iter().zip(expected) {
        assert!(
            a.is_finite() && (a - b).abs() <= tol,
            "{a} != {b} (tol {tol})"
        );
    }
}

fn assert_centered(data: ArrayView2<'_, f64>, tol: f64) {
    for column in data.columns() {
        assert!(
            column.sum().abs() <= tol,
            "nonzero column sum: {}",
            column.sum()
        );
    }
}

#[test]
fn regular_simplex_retains_repeated_eigenvalues_without_sign_assumptions() {
    let d = Array2::from_shape_fn((4, 4), |(i, j)| if i == j { 0. } else { 1. });
    let model = Mds::new().n_components(3);
    let embedding = model.fit_transform_distances(d.view()).unwrap();
    let model = model.fit_distances(d.view()).unwrap();
    assert_eq!(embedding.dim(), (4, 3));
    assert_close(distances(embedding.view()).view(), d.view(), 1e-8);
    let eig = model.eigenvalues();
    for actual in eig.iter().take(3) {
        assert!((actual - 0.5).abs() < 1e-9);
    }
    assert!(eig[3].abs() < 1e-9);
}

#[test]
fn raw_features_and_precomputed_distances_agree_as_grams() {
    let data = array![
        [1., 2., 3.],
        [-2., 1., 5.],
        [4., -1., 2.],
        [0., 6., 1.],
        [5., 3., -2.]
    ];
    let a = Mds::new()
        .n_components(3)
        .fit_transform(data.view())
        .unwrap();
    let b = Mds::new()
        .n_components(3)
        .fit_transform_distances(distances(data.view()).view())
        .unwrap();
    assert_close(a.dot(&a.t()).view(), b.dot(&b.t()).view(), 1e-8);
    assert_close(
        distances(a.view()).view(),
        distances(data.view()).view(),
        1e-8,
    );
}

#[test]
fn lower_rank_projection_discards_the_smallest_positive_mode() {
    let data = array![[-2., -1.], [-2., 1.], [2., -1.], [2., 1.]];
    let embedding = Mds::new()
        .n_components(1)
        .fit_transform(data.view())
        .unwrap();
    let gram = embedding.dot(&embedding.t());
    let x = data.column(0);
    let expected = Array2::from_shape_fn((4, 4), |(i, j)| x[i] * x[j]);
    assert_close(gram.view(), expected.view(), 1e-8);
}

#[test]
fn non_euclidean_distances_keep_negative_eigenvalues_but_not_negative_modes() {
    // A triangle with sides 1, 1, 3 violates the triangle inequality.
    // Eigenvalues of -J D^2 J/2 are 9/2, 0, -5/6.
    let d = array![[0., 1., 3.], [1., 0., 1.], [3., 1., 0.]];
    let model = Mds::new().n_components(3);
    let embedding = model.fit_transform_distances(d.view()).unwrap();
    let model = model.fit_distances(d.view()).unwrap();
    let eig = model.eigenvalues();
    for (actual, expected) in eig.iter().zip([4.5, 0., -5. / 6.]) {
        assert!((actual - expected).abs() < 1e-9, "{actual} != {expected}");
    }
    assert_eq!(embedding.dim(), (3, 3));
    assert!(embedding.iter().all(|v| v.is_finite()));
    assert!(embedding.slice(s![.., 1..]).iter().all(|v| v.abs() < 1e-9));
    assert_centered(embedding.view(), 1e-9);
}

#[test]
fn repeated_and_constant_points_are_supported_and_extra_modes_are_zero() {
    let data = array![[0., 0.], [0., 0.], [3., 4.], [3., 4.]];
    let embedding = Mds::new()
        .n_components(4)
        .fit_transform(data.view())
        .unwrap();
    assert_eq!(embedding.dim(), (4, 4));
    assert_close(
        distances(embedding.view()).view(),
        distances(data.view()).view(),
        1e-8,
    );
    assert!(embedding.slice(s![.., 1..]).iter().all(|v| v.abs() < 1e-8));
    let constant = Array2::from_elem((5, 3), 7.);
    let model = Mds::new().n_components(3);
    let zero = model.fit_transform(constant.view()).unwrap();
    let model = model.fit(constant.view()).unwrap();
    assert!(zero.iter().all(|v| *v == 0.));
    assert!(model.eigenvalues().iter().all(|v| *v == 0.));
}

#[test]
fn one_point_has_zero_embedding() {
    let model = Mds::new().n_components(1);
    let embedding = model.fit_transform(array![[42., -8.]].view()).unwrap();
    let model = model.fit(array![[42., -8.]].view()).unwrap();
    assert_eq!(embedding, array![[0.]]);
    assert_eq!(model.eigenvalues().to_vec(), vec![0.]);
}

#[test]
fn accepts_noncontiguous_input_and_distances() {
    let raw = array![[0., 99., 0.], [1., 99., 0.], [1., 99., 2.], [0., 99., 2.]];
    let data = raw.slice(s![..;-1, ..;2]);
    let a = Mds::new().n_components(2).fit_transform(data).unwrap();
    assert_close(distances(a.view()).view(), distances(data).view(), 1e-8);
    let d = distances(data);
    let reversed = d.slice(s![..;-1, ..;-1]);
    let b = Mds::new()
        .n_components(2)
        .fit_transform_distances(reversed)
        .unwrap();
    assert_close(distances(b.view()).view(), reversed, 1e-8);
}

#[test]
fn rejects_invalid_shapes_components_and_nonfinite_values() {
    assert!(
        Mds::new()
            .n_components(1)
            .fit_transform(Array2::<f64>::zeros((0, 2)).view())
            .is_err()
    );
    assert!(
        Mds::new()
            .n_components(1)
            .fit_transform(Array2::<f64>::zeros((3, 0)).view())
            .is_err()
    );
    assert!(
        Mds::new()
            .n_components(0)
            .fit_transform(array![[0.], [1.]].view())
            .is_err()
    );
    assert!(
        Mds::new()
            .n_components(3)
            .fit_transform(array![[0.], [1.]].view())
            .is_err()
    );
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(
            Mds::new()
                .n_components(1)
                .fit_transform(array![[bad], [1.]].view())
                .is_err()
        );
        assert!(
            Mds::new()
                .n_components(1)
                .fit_transform_distances(array![[0., bad], [bad, 0.]].view())
                .is_err()
        );
    }
    assert!(
        Mds::new()
            .n_components(1)
            .fit_transform_distances(Array2::<f64>::zeros((0, 0)).view())
            .is_err()
    );
    assert!(
        Mds::new()
            .n_components(1)
            .fit_transform_distances(Array2::<f64>::zeros((2, 3)).view())
            .is_err()
    );
}

#[test]
fn rejects_asymmetric_negative_and_nonzero_diagonal_distances() {
    for d in [
        array![[0., 1.], [2., 0.]],
        array![[0., -1.], [-1., 0.]],
        array![[0.01, 1.], [1., 0.]],
    ] {
        assert!(
            Mds::new()
                .n_components(1)
                .fit_transform_distances(d.view())
                .is_err()
        );
    }
}

#[test]
fn distance_roundoff_tolerance_is_explicit_and_small() {
    // Accept <= 1e-12 * max(1, largest distance) perturbations, symmetrize
    // accepted off-diagonal pairs, and clear accepted near-zero diagonals.
    let d = array![[1e-13, 1. + 1e-13], [1., 0.]];
    let result = Mds::new()
        .n_components(1)
        .fit_transform_distances(d.view())
        .unwrap();
    assert!((distances(result.view())[[0, 1]] - 1.).abs() < 1e-11);
    let d = array![[0., -1e-13], [-1e-13, 0.]];
    let result = Mds::new()
        .n_components(1)
        .fit_transform_distances(d.view())
        .unwrap();
    assert!(result.iter().all(|v| v.abs() < 1e-11));
}

#[test]
fn finite_extreme_inputs_return_error_rather_than_nonfinite_embedding() {
    let d = array![[0., f64::MAX], [f64::MAX, 0.]];
    assert!(
        Mds::new()
            .n_components(1)
            .fit_transform_distances(d.view())
            .is_err()
    );
    let x = array![[f64::MAX], [-f64::MAX]];
    assert!(Mds::new().n_components(1).fit_transform(x.view()).is_err());
}

fn cloud() -> impl Strategy<Value = Array2<f64>> {
    prop::collection::vec((-10i32..11, -10i32..11, -10i32..11), 4..10).prop_map(|rows| {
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
    #![proptest_config(ProptestConfig::with_cases(32))]
    #[test]
    fn full_euclidean_embedding_preserves_distances_and_is_centered(data in cloud()) {
        let model = Mds::new().n_components(3);
        let embedding = model.fit_transform(data.view()).unwrap();
        let model = model.fit(data.view()).unwrap();
        assert_close(distances(embedding.view()).view(), distances(data.view()).view(), 1e-6);
        assert_centered(embedding.view(), 1e-6);
        let eig = model.eigenvalues();
        prop_assert!(eig.iter().zip(eig.iter().skip(1)).all(|(a,b)| a >= b));
        prop_assert!(eig.iter().skip(3).all(|v| v.abs() < 1e-7));
    }

    #[test]
    fn translation_rotation_reflection_and_sample_permutation_preserve_geometry(data in cloud(), shift in -20f64..20.) {
        // Orthogonal map (x,y,z) -> (-y,z,x), plus a common translation.
        let transformed = Array2::from_shape_fn(data.dim(), |(i,j)| match j {
            0 => -data[[i,1]] + shift,
            1 => data[[i,2]] - shift,
            _ => data[[i,0]] + 2. * shift,
        });
        let a = Mds::new().n_components(2).fit_transform(data.view()).unwrap();
        let b = Mds::new().n_components(2).fit_transform(transformed.view()).unwrap();
        // Truncation through a repeated eigenvalue can choose a different valid
        // subspace; compare full rank for the geometry assertion instead.
        let af = Mds::new().n_components(3).fit_transform(data.view()).unwrap();
        let bf = Mds::new().n_components(3).fit_transform(transformed.view()).unwrap();
        assert_close(distances(af.view()).view(), distances(bf.view()).view(), 1e-6);
        prop_assert!((a.mapv(|x| x*x).sum() - b.mapv(|x| x*x).sum()).abs() < 1e-6);
        let reversed = data.slice(s![..;-1, ..]);
        let c = Mds::new().n_components(3).fit_transform(reversed).unwrap();
        let dc = distances(c.view());
        assert_close(distances(af.view()).view(), dc.slice(s![..;-1, ..;-1]), 1e-6);
    }

    #[test]
    fn scaling_scales_distances_and_eigenvalues(data in cloud(), scale in 0.25f64..4.) {
        let model = Mds::new().n_components(3);
        let a = model.fit_transform(data.view()).unwrap();
        let model = model.fit(data.view()).unwrap();
        let eig = model.eigenvalues().to_owned();
        let scaled_model = Mds::new().n_components(3);
        let b = scaled_model.fit_transform((&data * scale).view()).unwrap();
        let scaled_model = scaled_model.fit((&data * scale).view()).unwrap();
        assert_close(distances(b.view()).view(), (distances(a.view()) * scale).view(), 1e-6);
        for (original, scaled) in eig.iter().zip(scaled_model.eigenvalues()) {
            prop_assert!((scaled - original * scale * scale).abs() < 1e-6);
        }
    }
}

#[test]
fn tiny_and_large_distance_scales_preserve_relative_geometry() {
    let data = array![[-2., -1.], [-2., 1.], [2., -1.], [2., 1.]];
    let reference = distances(data.view());
    for scale in [1e-10, 1e-5, 1e5, 1e10] {
        let d = &reference * scale;
        let model = Mds::new().n_components(2);
        let embedding = model.fit_transform_distances(d.view()).unwrap();
        let model = model.fit_distances(d.view()).unwrap();
        let recovered = distances(embedding.view()) / scale;
        assert_close(recovered.view(), reference.view(), 1e-7);
        let eig = model.eigenvalues();
        assert!((eig[0] / scale.powi(2) - 16.).abs() < 1e-7);
        assert!((eig[1] / scale.powi(2) - 4.).abs() < 1e-7);
    }
}

// BATCH 2 PENDING: awaiting replacement by Sonnet; see the commit message and
// the PR's pending list. Do not merge while this block exists.
/*
#[test]
fn rectangle_has_analytic_spectrum_and_recovers_distances() {
    let data = array![[-2., -1.], [-2., 1.], [2., -1.], [2., 1.]];
    let mut model = Mds::new().n_components(2);
    assert!(model.eigenvalues().is_none());
    let embedding = model.fit_transform(data.view()).unwrap();
    let eig = model.eigenvalues().unwrap();
    assert_eq!(eig.len(), 4);
    for (actual, expected) in eig.iter().zip([16., 4., 0., 0.]) {
        assert!((actual - expected).abs() < 1e-9);
    }
    assert_centered(embedding.view(), 1e-9);
    assert_close(
        distances(embedding.view()).view(),
        distances(data.view()).view(),
        1e-9,
    );
}
*/
