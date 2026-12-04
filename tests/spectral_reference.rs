//! Reference tests for spectral embedding: golden fixtures from scikit-learn,
//! SciPy and ManifoldLearning.jl, plus cases ported from scikit-learn
//! (BSD-3-Clause). See docs/tests-manifold.md and THIRD_PARTY_NOTICES.

mod reference_support;

use ndarray::{Array2, array};
use raso::projection::{KnnGraph, SpectralEmbedding, SpectralEmbeddingModel};
use reference_support::*;

fn fitted(affinity: &Array2<f64>, k: usize) -> (SpectralEmbeddingModel, Array2<f64>) {
    let model = SpectralEmbedding::new().n_components(k);
    let embedding = model.fit_transform_affinity(affinity.view()).expect("fit");
    let model = model.fit_affinity(affinity.view()).expect("fit");
    (model, embedding)
}

/// All references embed the same affinity matrix.
fn golden(input: &str, reference: &str) {
    let (input, reference) = (load(input), load(reference));
    let (model, embedding) = fitted(&matrix(&input["affinity"]), count(&input, "n_components"));
    if !reference["eigenvalues"].is_null() {
        // Laplacian eigenvalues lie in [0, 2]; an absolute bound is relative to that.
        values_close(
            "eigenvalue",
            &model.eigenvalues().to_vec(),
            &numbers(&reference["eigenvalues"]),
            TOL,
            1.0,
        );
    }
    columns_up_to_sign(
        "embedding",
        &embedding,
        &matrix(&reference["embedding"]),
        TOL,
        None,
    );
}

/// raso's graph from raw data equals the exclude-self construction, which is
/// scikit-learn's with one more neighbour (it counts each point itself).
fn graph(input: &str, key: &str) {
    let input = load(input);
    let built = KnnGraph::from_data(matrix(&input["data"]).view(), count(&input, "n_neighbors"))
        .expect("graph");
    assert_eq!(built.affinity(), &matrix(&input[key]));
}

macro_rules! golden {
    ($name:ident) => {
        mod $name {
            use super::*;
            const INPUT: &str =
                include_str!(concat!("fixtures/spectral/", stringify!($name), ".json"));
            #[test]
            fn matches_sklearn_and_scipy() {
                golden(INPUT, INPUT);
            }
            #[test]
            fn matches_manifoldlearning() {
                golden(
                    INPUT,
                    include_str!(concat!("fixtures/spectral/", stringify!($name), ".jl.json")),
                );
            }
        }
    };
}

golden!(knn_swiss_roll);
golden!(knn_moons);
golden!(knn_gaussian);
golden!(weighted_rbf);

const DATA: [&str; 3] = [
    include_str!("fixtures/spectral/knn_swiss_roll.json"),
    include_str!("fixtures/spectral/knn_moons.json"),
    include_str!("fixtures/spectral/knn_gaussian.json"),
];

/// raso's affinity at `n_neighbors = k` is the fixture's, and the fixture's is
/// scikit-learn's own at `k + 1`.
#[test]
fn neighbor_affinity_excludes_self() {
    for input in DATA {
        graph(input, "affinity");
        let fixture = load(input);
        assert_eq!(
            matrix(&fixture["affinity"]),
            matrix(&fixture["affinity_k_plus_one"])
        );
    }
}

/// Intended: `n_neighbors` excludes the point itself. scikit-learn 1.9.1
/// `SpectralEmbedding`
/// (<https://github.com/scikit-learn/scikit-learn/blob/1.9.1/sklearn/manifold/_spectral_embedding.py>)
/// counts it: its value is raso's plus one (see `neighbor_affinity_excludes_self`).
#[test]
fn sklearn_affinity_at_the_same_k_has_one_neighbor_fewer() {
    for input in DATA {
        let input = load(input);
        let k = count(&input, "n_neighbors");
        let built = KnnGraph::from_data(matrix(&input["data"]).view(), k).expect("graph");
        assert_ne!(built.affinity(), &matrix(&input["affinity_same_k"]));
        let fewer = KnnGraph::from_data(matrix(&input["data"]).view(), k - 1).expect("graph");
        assert_eq!(fewer.affinity(), &matrix(&input["affinity_same_k"]));
    }
}

/// scikit-learn's own `rbf_kernel` output is symmetric only to rounding.
#[test]
fn affinity_symmetric_to_rounding_is_accepted() {
    let input = load(include_str!("fixtures/spectral/weighted_rbf.json"));
    let raw = matrix(&input["affinity_as_computed"]);
    assert!(
        SpectralEmbedding::new()
            .fit_transform_affinity(raw.view())
            .is_ok()
    );
}

// ---------------------------------------------------------------- ported cases
// https://github.com/scikit-learn/scikit-learn/blob/1.9.1/sklearn/manifold/tests/test_spectral_embedding.py
// (BSD-3-Clause)

/// `test_spectral_embedding_two_components`: one component, thresholded at zero,
/// separates two blocks joined by a single edge.
#[test]
fn sklearn_two_weakly_joined_blocks_are_separated() {
    let n = 100;
    let noise = normal(2 * n, 2 * n, 71);
    let mut raw = Array2::from_shape_fn((2 * n, 2 * n), |(i, j)| {
        if (i < n) == (j < n) {
            noise[[i, j]].abs() + 2.0
        } else {
            0.0
        }
    });
    raw[[0, n + 1]] = 1.0;
    raw[[n + 1, 0]] = 1.0;
    raw.diag_mut().fill(0.0);
    let affinity = (&raw + &raw.t()) * 0.5;
    let (_, embedding) = fitted(&affinity, 1);
    let side = |i: usize| embedding[[i, 0]] < 0.0;
    assert!((0..2 * n).all(|i| side(i) == side(if i < n { 0 } else { n })));
    assert_ne!(side(0), side(n));
}

/// `test_connectivity`; raso requires a zero diagonal.
#[test]
fn sklearn_connectivity_is_detected() {
    let disconnected = array![
        [0., 0., 0., 0., 0.],
        [0., 0., 1., 0., 0.],
        [0., 1., 0., 1., 0.],
        [0., 0., 1., 0., 1.],
        [0., 0., 0., 1., 0.]
    ];
    assert!(
        SpectralEmbedding::new()
            .fit_transform_affinity(disconnected.view())
            .is_err()
    );
    let mut connected = disconnected;
    connected[[0, 1]] = 1.0;
    connected[[1, 0]] = 1.0;
    assert!(
        SpectralEmbedding::new()
            .fit_transform_affinity(connected.view())
            .is_ok()
    );
}

/// `test_spectral_embedding_deterministic`.
#[test]
fn sklearn_repeated_embeddings_agree() {
    let x = normal(10, 30, 72);
    let mut affinity = Array2::from_shape_fn((10, 10), |(i, j)| {
        let d = &x.row(i) - &x.row(j);
        (-d.dot(&d) / 30.0).exp()
    });
    affinity.diag_mut().fill(0.0);
    assert_eq!(fitted(&affinity, 2).1, fitted(&affinity, 2).1);
}
