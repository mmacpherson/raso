//! Reference tests for classical MDS: golden fixtures from scikit-learn, R
//! cmdscale and MultivariateStats.jl, plus cases ported from scikit-learn
//! (BSD-3-Clause) and MultivariateStats.jl (MIT). See docs/tests-mds.md and
//! THIRD_PARTY_NOTICES.

mod reference_support;

use ndarray::{Array2, array, s};
use raso::projection::Mds;
use raso::projection::mds::MdsError;
use reference_support::*;

fn fit(distances: &Array2<f64>, k: usize) -> (Array2<f64>, Vec<f64>) {
    let model = Mds::new().n_components(k);
    let embedding = model
        .fit_transform_distances(distances.view())
        .expect("fit");
    let model = model.fit_distances(distances.view()).expect("fit");
    (embedding, model.eigenvalues().to_vec())
}

/// Eigenvalues are compared relative to the largest: classical MDS determines
/// the spectrum to that absolute accuracy. `reference` may list only a leading
/// part of the spectrum.
fn golden(input: &str, reference: &str) {
    let (input, reference) = (load(input), load(reference));
    let k = count(&input, "n_components");
    let distances = matrix(&input["distances"]);
    let (embedding, values) = fit(&distances, k);
    let expected = numbers(&reference["eigenvalues"]);
    let largest = expected[0];
    values_close(
        "eigenvalue",
        &values[..expected.len()],
        &expected,
        TOL,
        largest,
    );
    columns_up_to_sign(
        "embedding",
        &embedding,
        &matrix(&reference["embedding"]),
        TOL,
        Some(largest.sqrt()),
    );
    if !input["points"].is_null() {
        let model = Mds::new().n_components(k);
        let from_points = model
            .fit_transform(matrix(&input["points"]).view())
            .expect("fit");
        columns_up_to_sign(
            "from points",
            &from_points,
            &embedding,
            TOL,
            Some(largest.sqrt()),
        );
    }
}

macro_rules! golden {
    ($name:ident) => {
        mod $name {
            use super::*;
            const INPUT: &str = include_str!(concat!("fixtures/mds/", stringify!($name), ".json"));
            #[test]
            fn matches_sklearn() {
                golden(INPUT, INPUT);
            }
            #[test]
            fn matches_r_cmdscale() {
                golden(
                    INPUT,
                    include_str!(concat!("fixtures/mds/", stringify!($name), ".r.json")),
                );
            }
            #[test]
            fn matches_multivariatestats() {
                golden(
                    INPUT,
                    include_str!(concat!("fixtures/mds/", stringify!($name), ".jl.json")),
                );
            }
        }
    };
}

golden!(euclidean);
golden!(rank_two);
golden!(cityblock);
golden!(large_scale);

// ---------------------------------------------------------------- ported cases
// scikit-learn: https://github.com/scikit-learn/scikit-learn/blob/1.9.1/sklearn/manifold/tests/test_classical_mds.py
// MultivariateStats.jl: https://github.com/JuliaStats/MultivariateStats.jl/blob/v0.10.5/test/cmds.jl

fn pairwise(x: &Array2<f64>) -> Array2<f64> {
    Array2::from_shape_fn((x.nrows(), x.nrows()), |(i, j)| {
        let d = &x.row(i) - &x.row(j);
        d.dot(&d).sqrt()
    })
}

fn matrices_close(a: &Array2<f64>, e: &Array2<f64>, atol: f64) {
    assert_eq!(a.dim(), e.dim());
    for (&a, &e) in a.iter().zip(e) {
        close("element", a, e, atol);
    }
}

/// Ported from `test_classical_mds_equivalent_to_pca` (scikit-learn,
/// BSD-3-Clause), on seeded data of iris's shape. Upstream rtol is 1e-7.
#[test]
fn sklearn_equivalent_to_pca() {
    use raso::projection::Pca;
    let x = normal(150, 4, 41);
    let mds = Mds::new();
    let z = mds.fit_transform(x.view()).unwrap();
    let mds = mds.fit(x.view()).unwrap();
    let pca = Pca::new();
    let scores = pca.fit_transform(x.view()).unwrap();
    let pca = pca.fit(x.view()).unwrap();
    columns_up_to_sign("pca", &z, &scores, 1e-7, None);
    let singular = pca.explained_variance().mapv(|v| (v * 149.0).sqrt());
    let roots: Vec<f64> = mds.eigenvalues().iter().take(2).map(|v| v.sqrt()).collect();
    relative("singular values", &roots, &singular.to_vec(), 1e-7);
}

/// Ported from `test_classical_mds_equivalent_on_data_and_distances`
/// (scikit-learn, BSD-3-Clause).
#[test]
fn sklearn_data_and_distances_agree() {
    let x = normal(150, 4, 42);
    let from_data = Mds::new().fit_transform(x.view()).unwrap();
    let (from_distances, _) = fit(&pairwise(&x), 2);
    columns_up_to_sign("embedding", &from_data, &from_distances, 1e-7, None);
}

/// Ported from `test_classical_mds_wrong_inputs` (scikit-learn, BSD-3-Clause).
#[test]
fn sklearn_non_symmetric_and_non_square_distances_are_rejected() {
    let asymmetric = array![[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]];
    assert!(
        Mds::new()
            .fit_transform_distances(asymmetric.view())
            .is_err()
    );
    let oblong = array![[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]];
    assert!(Mds::new().fit_transform_distances(oblong.view()).is_err());
}

/// Ported from the opening of `@testset "MDS"` (MultivariateStats.jl, MIT):
/// three-dimensional points are recovered up to isometry.
#[test]
fn multivariatestats_recovers_distances() {
    let d0 = pairwise(&normal(10, 3, 43));
    let (x, _) = fit(&d0, 3);
    matrices_close(&pairwise(&x), &d0, 1e-7);
}

/// Ported from "MDS embeddings in dimensions >= number of points" (same file).
#[test]
fn multivariatestats_dimensions_up_to_point_count() {
    let d = array![[0.0, 1.0], [1.0, 0.0]];
    let (two, _) = fit(&d, 2);
    columns_up_to_sign(
        "two",
        &two,
        &array![[-0.5, 0.0], [0.5, 0.0]],
        1e-9,
        Some(1.0),
    );
}

/// From the `maxoutdim=3` half of the same case: MultivariateStats 0.10.5 pads
/// dimensions beyond the point count with zeros
/// (<https://github.com/JuliaStats/MultivariateStats.jl/blob/v0.10.5/src/cmds.jl>).
/// raso intentionally rejects them. Conversion: request `n` and append zeros.
#[test]
fn more_dimensions_than_points_are_rejected_and_pad_to_match() {
    let d = array![[0.0, 1.0], [1.0, 0.0]];
    let outcome = Mds::new().n_components(3).fit_transform_distances(d.view());
    assert_eq!(
        outcome,
        Err(MdsError::InvalidComponents {
            n_components: 3,
            n_samples: 2
        })
    );
    let (two, _) = fit(&d, 2);
    let mut padded = Array2::zeros((2, 3));
    padded.slice_mut(s![.., ..2]).assign(&two);
    columns_up_to_sign(
        "padded",
        &padded,
        &array![[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]],
        1e-9,
        Some(1.0),
    );
}

/// From the `#10` regression (same file): MultivariateStats accepts a
/// similarity-like matrix with unit diagonal and returns the embedding kept in
/// the fixture. raso intentionally requires a zero diagonal up to round-off; no
/// conversion reproduces upstream's result.
#[test]
fn materially_non_zero_diagonal_is_rejected() {
    let input = load(include_str!(
        "fixtures/mds/multivariatestats_issue10_input.json"
    ));
    assert_eq!(matrix(&input["expected"]).dim(), (10, 2));
    let outcome = Mds::new().fit_transform_distances(matrix(&input["matrix"]).view());
    assert_eq!(outcome, Err(MdsError::InvalidDistances));
    // Round-off on the diagonal is tolerated.
    let nearly = array![[1e-15, 1.0], [1.0, 0.0]];
    assert!(
        Mds::new()
            .n_components(1)
            .fit_transform_distances(nearly.view())
            .is_ok()
    );
}

/// Ported from the degenerate-problem case (same file).
#[test]
fn multivariatestats_all_zero_distances() {
    let (x, _) = fit(&Array2::zeros((10, 10)), 3);
    assert_eq!(x, Array2::<f64>::zeros((10, 3)));
}

/// Ported from the "out-of-sample" block (same file), fitting parts only: raso
/// has no out-of-sample projection.
#[test]
fn multivariatestats_square_and_its_extension() {
    let d = array![
        [0.0, 1.0, 2.0, 1.0],
        [1.0, 0.0, 1.0, 2.0],
        [2.0, 1.0, 0.0, 1.0],
        [1.0, 2.0, 1.0, 0.0]
    ];
    let mut extended = Array2::zeros((5, 5));
    extended.slice_mut(s![..4, ..4]).assign(&d);
    for i in 0..4 {
        extended[[i, 4]] = 0.5;
        extended[[4, i]] = 0.5;
    }
    for squared in [d, extended] {
        let (x, _) = fit(&squared.mapv(f64::sqrt), 2);
        matrices_close(&pairwise(&x).mapv(|v| v * v), &squared, 1e-6);
    }
}
