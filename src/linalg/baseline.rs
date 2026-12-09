//! Solver-independent baseline for the symmetric eigensolver (stage a of the
//! eigensolver replacement, bead raso-6vt B).
//!
//! These tests are written against the solver's current interface and pass on
//! today's cyclic Jacobi. They are the acceptance test for any replacement: they
//! pin **what an eigensolver must deliver** (orthonormal vectors, a small
//! residual, eigenvalues and invariant subspaces that match references, safe
//! behaviour on hard inputs, stop semantics, determinism) and nothing that only
//! one algorithm's rounding produces: not the order in which values are returned,
//! not eigenvector signs, not the number or totals of progress events.
//!
//! # Bounds and their constants
//!
//! Every quantity has its own bound, in units of `n * EPSILON`; a single
//! eigenvalue-scaled tolerance would shrink and grow with the matrix's scale and
//! mean nothing for vectors, which are dimensionless.
//!
//! | quantity | measured | bound |
//! | --- | --- | --- |
//! | orthogonality `max|V^T V - I|` | ratio to `n * eps` | [`C_ORTHO`] |
//! | residual `max|A V - V L|` | ratio to `n * eps * (n * max|A|)`, on a copy scaled by an exact power of two | [`C_RESIDUAL`] |
//! | reconstruction `max|V L V^T - A|` | same ratio | [`C_RESIDUAL`] |
//! | eigenvalue `|l - l_ref|` | ratio to `n * eps * max|l_ref|` | [`C_EIGENVALUE`] |
//! | invariant subspace `max|P - P_ref|` | ratio to `n * eps * max|l_ref| / gap`, or `n * eps` for the whole space | [`C_SUBSPACE`] |
//!
//! The constants, how much margin Jacobi has under each (and LAPACK, whose
//! eigenvectors are also run through the checks), and the rule that they are
//! **not loosened to admit a new solver without a stated reason** are recorded in
//! the pull request that introduced this module, and `report_margins` (ignored by
//! default) prints them: `cargo test --lib report_margins -- --ignored --nocapture`.
//!
//! Subspaces: eigenvalues of the reference spectrum are grouped into clusters
//! (neighbours closer than [`CLUSTER_TOLERANCE`] of the largest `|l|`), and a
//! cluster is compared only when its gap to the rest of the spectrum is at least
//! [`RESOLVED`] times `n * eps * max|l|`; a one-member cluster is an axis, a
//! larger one is compared by its projector, so how a solver splits a tie never
//! matters. The gap is measured from the reference spectrum.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::needless_range_loop,
    reason = "test code indexes small fixed matrices and converts sizes to f64"
)]

use super::{NoConvergence, symmetric_eigen, symmetric_eigen_descending, symmetric_eigen_observed};
use crate::Progress;
use crate::progress::{Checkpoints, Inner, Watch};
use ndarray::{Array1, Array2, ShapeBuilder, array};
use std::ops::ControlFlow;
use std::panic::{AssertUnwindSafe, catch_unwind};

const EPS: f64 = f64::EPSILON;

/// Orthogonality and normalisation, in units of `n * EPS`.
const C_ORTHO: f64 = 16.0;
/// Residual and reconstruction, in units of `n * EPS * (n * max|A|)`.
const C_RESIDUAL: f64 = 4.0;
/// Eigenvalue error, in units of `n * EPS * max|l|`.
const C_EIGENVALUE: f64 = 4.0;
/// Invariant subspaces, in units of `n * EPS * max|l| / gap` or `n * EPS` for the whole space.
const C_SUBSPACE: f64 = 16.0;
/// Reference eigenvalues closer than this fraction of `max|l|` form one cluster.
const CLUSTER_TOLERANCE: f64 = 1e-8;
/// A cluster is compared when its gap is at least this many `n * EPS * max|l|`.
const RESOLVED: f64 = 1e4;

// ------------------------------------------------------------------ support

/// An exact power of two, for `-1022 <= e <= 1023`.
fn pow2(e: i32) -> f64 {
    assert!((-1022..=1023).contains(&e), "exponent {e}");
    f64::from_bits(u64::try_from(1023 + e).expect("positive") << 52)
}

/// `x * 2^e` by two exact steps, so that neither factor overflows.
fn times_pow2(x: f64, e: i32) -> f64 {
    let half = e / 2;
    x * pow2(half) * pow2(e - half)
}

/// The exponent `e` with `max|a| * 2^-e` in `[1, 2)`; 0 for a zero matrix.
fn exponent_of_max(a: &Array2<f64>) -> i32 {
    let m = a.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    if m == 0.0 {
        return 0;
    }
    assert!(m.is_normal(), "baseline matrices are in the normal range");
    i32::try_from((m.to_bits() >> 52) & 0x7ff).expect("exponent field") - 1023
}

/// Eigenpairs sorted ascending by value, vectors as columns.
struct Eig {
    values: Vec<f64>,
    vectors: Array2<f64>,
}

fn sorted(values: &Array1<f64>, vectors: &Array2<f64>) -> Eig {
    let n = values.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| values[i].total_cmp(&values[j]));
    Eig {
        values: order.iter().map(|&i| values[i]).collect(),
        vectors: Array2::from_shape_fn((n, n), |(r, c)| vectors[[r, order[c]]]),
    }
}

fn solve(a: &Array2<f64>) -> Eig {
    let (values, vectors) = symmetric_eigen(a.clone()).expect("converges");
    sorted(&values, &vectors)
}

fn max_abs(a: &Array2<f64>) -> f64 {
    a.iter().fold(0.0_f64, |m, v| {
        assert!(v.is_finite(), "non-finite entry in a matrix bound");
        m.max(v.abs())
    })
}

/// `max|V^T V - I|` in units of `n * EPS`.
fn orthogonality(v: &Array2<f64>) -> f64 {
    let n = v.nrows();
    let gram = v.t().dot(v);
    let mut worst = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            let target = if i == j { 1.0 } else { 0.0 };
            let error = (gram[[i, j]] - target).abs();
            assert!(error.is_finite(), "non-finite orthogonality error");
            worst = worst.max(error);
        }
    }
    worst / (n as f64 * EPS)
}

/// `A V - V L` and `V L V^T - A`, on copies scaled by the exact power of two that puts
/// `max|A|` in `[1, 2)`, in units of `n * EPS * (n * max|A_scaled|)`: no overflow or
/// underflow of the check itself, and a bound that does not depend on the matrix's units.
fn residual_and_reconstruction(a: &Array2<f64>, e: &Eig) -> (f64, f64) {
    assert!(
        e.values
            .iter()
            .chain(e.vectors.iter())
            .all(|v| v.is_finite()),
        "expected finite eigenpairs for a finite input"
    );
    let n = a.nrows();
    let shift = exponent_of_max(a);
    let a_s = a.mapv(|x| times_pow2(x, -shift));
    let lambda: Array1<f64> = e.values.iter().map(|&l| times_pow2(l, -shift)).collect();
    let av = a_s.dot(&e.vectors);
    let vl = &e.vectors * &lambda;
    let residual = max_abs(&(&av - &vl));
    let rebuilt = vl.dot(&e.vectors.t());
    let reconstruction = max_abs(&(&rebuilt - &a_s));
    let unit = n as f64 * EPS * (n as f64 * max_abs(&a_s).max(1.0));
    (residual / unit, reconstruction / unit)
}

/// `|l - l_ref|` in units of `n * EPS * max|l_ref|`; a zero spectrum must be returned exactly.
fn eigenvalue_error(values: &[f64], reference: &[f64]) -> f64 {
    assert_eq!(values.len(), reference.len());
    assert!(values.iter().chain(reference).all(|v| v.is_finite()));
    let scale = reference.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let worst = values
        .iter()
        .zip(reference)
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    if scale == 0.0 {
        return if worst == 0.0 { 0.0 } else { f64::INFINITY };
    }
    worst / (values.len() as f64 * EPS * scale)
}

/// A reference: eigenvalues ascending, and (where known) eigenvectors as columns.
struct Reference {
    values: Vec<f64>,
    vectors: Option<Array2<f64>>,
}

/// The reference spectrum's clusters: `(first, last, gap)` index ranges, inclusive.
fn clusters(values: &[f64]) -> Vec<(usize, usize, f64)> {
    let scale = values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let mut out = Vec::new();
    let mut start = 0;
    for i in 1..=values.len() {
        if i == values.len() || values[i] - values[i - 1] > CLUSTER_TOLERANCE * scale {
            let below = if start == 0 {
                f64::INFINITY
            } else {
                values[start] - values[start - 1]
            };
            let above = if i == values.len() {
                f64::INFINITY
            } else {
                values[i] - values[i - 1]
            };
            out.push((start, i - 1, below.min(above)));
            start = i;
        }
    }
    out
}

/// Worst `max|P - P_ref|` over the resolved clusters, in units of
/// `n * EPS * max|l| / gap` (or `n * EPS` for the whole space), and how many clusters were compared.
fn subspace_error(candidate: &Eig, reference: &Reference) -> (f64, usize) {
    let Some(vectors) = &reference.vectors else {
        return (0.0, 0);
    };
    let n = reference.values.len();
    let scale = reference.values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let mut worst = 0.0_f64;
    let mut compared = 0;
    for (first, last, gap) in clusters(&reference.values) {
        if gap < RESOLVED * n as f64 * EPS * scale {
            continue;
        }
        compared += 1;
        let mine = candidate.vectors.slice(ndarray::s![.., first..=last]);
        let theirs = vectors.slice(ndarray::s![.., first..=last]);
        let difference = mine.dot(&mine.t()) - theirs.dot(&theirs.t());
        let unit = if gap.is_infinite() {
            n as f64 * EPS
        } else {
            n as f64 * EPS * scale / gap
        };
        worst = worst.max(max_abs(&difference) / unit);
    }
    (worst, compared)
}

/// What one case measured, each in the unit of its bound.
#[derive(Debug, Default, Clone, Copy)]
struct Ratios {
    ortho: f64,
    residual: f64,
    reconstruction: f64,
    eigenvalue: f64,
    subspace: f64,
    clusters_compared: usize,
}

fn measure(a: &Array2<f64>, e: &Eig, reference: &Reference) -> Ratios {
    let (residual, reconstruction) = residual_and_reconstruction(a, e);
    let (subspace, clusters_compared) = subspace_error(e, reference);
    Ratios {
        ortho: orthogonality(&e.vectors),
        residual,
        reconstruction,
        eigenvalue: eigenvalue_error(&e.values, &reference.values),
        subspace,
        clusters_compared,
    }
}

fn check(name: &str, r: Ratios) {
    assert!(r.ortho <= C_ORTHO, "{name}: orthogonality {r:?}");
    assert!(r.residual <= C_RESIDUAL, "{name}: residual {r:?}");
    assert!(
        r.reconstruction <= C_RESIDUAL,
        "{name}: reconstruction {r:?}"
    );
    assert!(r.eigenvalue <= C_EIGENVALUE, "{name}: eigenvalues {r:?}");
    assert!(r.subspace <= C_SUBSPACE, "{name}: subspaces {r:?}");
}

fn check_exact_diagonal_pairs(diagonal: &[f64], e: &Eig) {
    let n = diagonal.len();
    assert_eq!(e.values.len(), n);
    assert_eq!(e.vectors.dim(), (n, n));
    let mut seen_rows = vec![false; n];
    for (value, column) in e.values.iter().zip(e.vectors.columns()) {
        let mut nonzero = column
            .iter()
            .enumerate()
            .filter(|&(_, &entry)| entry != 0.0);
        let (row, entry) = nonzero.next().expect("eigenvector is a coordinate axis");
        assert_eq!(entry.abs(), 1.0);
        assert!(nonzero.next().is_none());
        assert!(!seen_rows[row], "a coordinate axis is used twice");
        assert_eq!(
            *value, diagonal[row],
            "eigenvalue must match the selected diagonal entry"
        );
        seen_rows[row] = true;
    }
}

// ------------------------------------------------------------------ references

/// Eigenpairs of the symmetric tridiagonal Toeplitz matrix with diagonal `a` and
/// off-diagonals `b`: `a + 2 b cos(k pi / (n + 1))`, vectors `sqrt(2 / (n + 1)) sin(j k pi / (n + 1))`.
fn toeplitz(n: usize, a: f64, b: f64) -> (Array2<f64>, Reference) {
    let matrix = Array2::from_shape_fn((n, n), |(i, j)| {
        if i == j {
            a
        } else if i.abs_diff(j) == 1 {
            b
        } else {
            0.0
        }
    });
    let denominator = (n + 1) as f64;
    let mut pairs: Vec<(f64, Vec<f64>)> = (1..=n)
        .map(|k| {
            let value = a + 2.0 * b * (k as f64 * std::f64::consts::PI / denominator).cos();
            let vector = (1..=n)
                .map(|j| {
                    (2.0 / denominator).sqrt()
                        * ((j * k) as f64 * std::f64::consts::PI / denominator).sin()
                })
                .collect();
            (value, vector)
        })
        .collect();
    pairs.sort_by(|x, y| x.0.total_cmp(&y.0));
    let vectors = Array2::from_shape_fn((n, n), |(r, c)| pairs[c].1[r]);
    (
        matrix,
        Reference {
            values: pairs.iter().map(|p| p.0).collect(),
            vectors: Some(vectors),
        },
    )
}

/// The Laplacian of the path graph on `n` vertices: values `2 - 2 cos(k pi / n)`,
/// vectors `c_k cos(k pi (j + 1/2) / n)`.
fn path_laplacian(n: usize) -> (Array2<f64>, Reference) {
    let matrix = Array2::from_shape_fn((n, n), |(i, j)| {
        if i == j {
            if i == 0 || i == n - 1 { 1.0 } else { 2.0 }
        } else if i.abs_diff(j) == 1 {
            -1.0
        } else {
            0.0
        }
    });
    let size = n as f64;
    let values: Vec<f64> = (0..n)
        .map(|k| 2.0 - 2.0 * (k as f64 * std::f64::consts::PI / size).cos())
        .collect();
    let vectors = Array2::from_shape_fn((n, n), |(j, k)| {
        let norm = if k == 0 {
            (1.0 / size).sqrt()
        } else {
            (2.0 / size).sqrt()
        };
        norm * (k as f64 * std::f64::consts::PI * (j as f64 + 0.5) / size).cos()
    });
    (
        matrix,
        Reference {
            values,
            vectors: Some(vectors),
        },
    )
}

/// A 2x2 `[[a, b], [b, c]]` and its closed-form eigenpairs.
fn two_by_two(a: f64, b: f64, c: f64) -> (Array2<f64>, Reference) {
    let mean = 0.5 * (a + c);
    let radius = (0.5 * (a - c)).hypot(b);
    let (low, high) = (mean - radius, mean + radius);
    // The eigenvector of `high` is (cos t, sin t) with tan 2t = 2b / (a - c).
    let angle = 0.5 * (2.0 * b).atan2(a - c);
    let (s, c2) = angle.sin_cos();
    let vectors = array![[-s, c2], [c2, s]];
    (
        array![[a, b], [b, c]],
        Reference {
            values: vec![low, high],
            vectors: Some(vectors),
        },
    )
}

/// `c I + rho z z^T`: `c` with multiplicity `n - 1` and `c + rho |z|^2` along `z`.
fn identity_plus_rank_one(n: usize, c: f64, rho: f64) -> (Array2<f64>, Reference) {
    let z = Array1::from_shape_fn(n, |i| 1.0 + 0.5 * i as f64);
    let norm2 = z.dot(&z);
    let matrix = Array2::from_shape_fn((n, n), |(i, j)| {
        rho * z[i] * z[j] + if i == j { c } else { 0.0 }
    });
    // An orthonormal basis with the outlier last: a Householder reflector mapping e_n to z/|z|.
    let unit = &z / norm2.sqrt();
    let mut u = unit;
    u[n - 1] -= 1.0;
    let u_norm2 = u.dot(&u);
    let basis = Array2::from_shape_fn((n, n), |(i, j)| {
        (if i == j { 1.0 } else { 0.0 }) - 2.0 * u[i] * u[j] / u_norm2
    });
    let mut values = vec![c; n - 1];
    values.push(c + rho * norm2);
    values.sort_by(f64::total_cmp);
    let low_first = rho > 0.0;
    let vectors = Array2::from_shape_fn((n, n), |(r, col)| {
        // The outlier is the last column of `basis` (the image of e_n).
        let source = if low_first {
            if col == n - 1 { n - 1 } else { col }
        } else if col == 0 {
            n - 1
        } else {
            col - 1
        };
        basis[[r, source]]
    });
    (
        matrix,
        Reference {
            values,
            vectors: Some(vectors),
        },
    )
}

fn fixture(text: &str) -> serde_json::Value {
    serde_json::from_str(text).expect("fixture json")
}

fn matrix_of(v: &serde_json::Value) -> Array2<f64> {
    let rows = v.as_array().expect("rows");
    let n = rows.len();
    Array2::from_shape_fn((n, n), |(i, j)| rows[i][j].as_f64().expect("number"))
}

fn floats(v: &serde_json::Value) -> Vec<f64> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|x| x.as_f64().expect("number"))
        .collect()
}

macro_rules! lapack_fixture {
    ($name:literal) => {
        concat!("../../tests/fixtures/eigen/", $name, ".json")
    };
}

/// The LAPACK fixtures (scipy `dsyev`, cross-checked by R and Julia, which share its library).
fn lapack_cases() -> Vec<(&'static str, Array2<f64>, Reference)> {
    let texts = [
        ("dense_10", include_str!(lapack_fixture!("dense_10"))),
        ("dense_40", include_str!(lapack_fixture!("dense_40"))),
        ("gram_30", include_str!(lapack_fixture!("gram_30"))),
        (
            "clustered_24",
            include_str!(lapack_fixture!("clustered_24")),
        ),
        (
            "graded_12_orders",
            include_str!(lapack_fixture!("graded_12_orders")),
        ),
        (
            "graded_30_orders",
            include_str!(lapack_fixture!("graded_30_orders")),
        ),
        (
            "indefinite_25",
            include_str!(lapack_fixture!("indefinite_25")),
        ),
        (
            "normalised_laplacian_30",
            include_str!(lapack_fixture!("normalised_laplacian_30")),
        ),
        (
            "swiss_roll_gram_50",
            include_str!(lapack_fixture!("swiss_roll_gram_50")),
        ),
        (
            "tridiagonal_18",
            include_str!(lapack_fixture!("tridiagonal_18")),
        ),
    ];
    texts
        .into_iter()
        .map(|(name, text)| {
            let v = fixture(text);
            let a = matrix_of(&v["matrix"]);
            let n = a.nrows();
            let by_column = v["eigenvectors_by_column"].as_array().expect("columns");
            let vectors =
                Array2::from_shape_fn((n, n), |(r, c)| by_column[c][r].as_f64().expect("number"));
            (
                name,
                a,
                Reference {
                    values: floats(&v["eigenvalues"]),
                    vectors: Some(vectors),
                },
            )
        })
        .collect()
}

/// Wilkinson's `W_21^+` and its eigenvalues to 40 digits (Sturm bisection in the generator).
fn wilkinson() -> (Array2<f64>, Reference) {
    let v = fixture(include_str!(lapack_fixture!("wilkinson_21_plus")));
    let diagonal = floats(&v["diagonal"]);
    let n = diagonal.len();
    let matrix = Array2::from_shape_fn((n, n), |(i, j)| {
        if i == j {
            diagonal[i]
        } else if i.abs_diff(j) == 1 {
            1.0
        } else {
            0.0
        }
    });
    let values = v["eigenvalues_decimal"]
        .as_array()
        .expect("decimal strings")
        .iter()
        .map(|s| s.as_str().expect("string").parse::<f64>().expect("decimal"))
        .collect();
    (
        matrix,
        Reference {
            values,
            vectors: None,
        },
    )
}

/// Every case with a reference, by name: closed forms, Wilkinson, the LAPACK fixtures.
fn suite() -> Vec<(String, Array2<f64>, Reference)> {
    let mut out: Vec<(String, Array2<f64>, Reference)> = Vec::new();
    for (name, (a, r)) in [
        ("toeplitz_12_(2,-1)", toeplitz(12, 2.0, -1.0)),
        ("toeplitz_25_(0,1)", toeplitz(25, 0.0, 1.0)),
        ("toeplitz_40_(-3,0.5)", toeplitz(40, -3.0, 0.5)),
        ("path_laplacian_20", path_laplacian(20)),
        ("two_by_two_generic", two_by_two(2.0, 1.0, -1.0)),
        ("two_by_two_negative_coupling", two_by_two(0.5, -3.0, 0.5)),
        ("two_by_two_large_gap", two_by_two(1e6, 1.0, -1e6)),
        ("two_by_two_tiny_coupling", two_by_two(1.0, 1e-9, 2.0)),
        (
            "identity_plus_rank_one_positive",
            identity_plus_rank_one(9, 2.0, 0.75),
        ),
        (
            "identity_plus_rank_one_negative",
            identity_plus_rank_one(9, 2.0, -0.25),
        ),
    ] {
        out.push((name.to_owned(), a, r));
    }
    let (a, r) = wilkinson();
    out.push(("wilkinson_21_plus".to_owned(), a, r));
    for (name, a, r) in lapack_cases() {
        out.push((format!("lapack_{name}"), a, r));
    }
    out
}

// ------------------------------------------------------------------ invariants and references

#[test]
fn every_reference_case_meets_every_bound() {
    for (name, a, reference) in suite() {
        let e = solve(&a);
        let r = measure(&a, &e, &reference);
        check(&name, r);
        if reference.vectors.is_some() && a.nrows() > 1 {
            assert!(
                r.clusters_compared > 0,
                "{name}: no cluster was resolved enough to compare"
            );
        }
    }
}

#[test]
fn bounds_reject_non_finite_eigenpairs_for_a_finite_input() {
    let (a, reference) = two_by_two(2.0, 1.0, -1.0);
    let valid = solve(&a);
    for invalid in [
        Eig {
            values: vec![f64::NAN; 2],
            vectors: valid.vectors.clone(),
        },
        Eig {
            values: valid.values,
            vectors: Array2::from_elem((2, 2), f64::NAN),
        },
    ] {
        assert!(catch_unwind(|| measure(&a, &invalid, &reference)).is_err());
    }
}

#[test]
fn reference_eigenvectors_meet_the_same_orthogonality_and_residual_bounds() {
    // The LAPACK vectors are held to the bounds the solver is held to: a bound LAPACK
    // itself could not meet would be measuring the reference, not the solver.
    for (name, a, reference) in suite() {
        let Some(vectors) = reference.vectors.clone() else {
            continue;
        };
        let e = Eig {
            values: reference.values.clone(),
            vectors,
        };
        let r = measure(&a, &e, &reference);
        check(&format!("reference {name}"), r);
    }
}

#[test]
fn the_descending_wrapper_returns_the_same_pairs_in_descending_order() {
    for (name, a, _) in suite().into_iter().take(14) {
        let (values, vectors) = symmetric_eigen_descending(a.clone()).expect("converges");
        assert!(
            values.to_vec().windows(2).all(|w| w[0] >= w[1]),
            "{name}: not descending"
        );
        let ascending: Vec<f64> = values.iter().rev().copied().collect();
        let e = Eig {
            values: ascending,
            vectors: Array2::from_shape_fn(vectors.dim(), |(r, c)| {
                vectors[[r, vectors.ncols() - 1 - c]]
            }),
        };
        let (residual, reconstruction) = residual_and_reconstruction(&a, &e);
        assert!(
            residual <= C_RESIDUAL && reconstruction <= C_RESIDUAL,
            "{name}"
        );
        assert!(orthogonality(&e.vectors) <= C_ORTHO, "{name}");
    }
}

// ------------------------------------------------------------------ hard matrices

/// A random symmetric matrix from a fixed seed (a small LCG: no dependency, same everywhere).
fn lcg_symmetric(n: usize, seed: u64) -> Array2<f64> {
    let mut state = seed;
    let mut next = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64) / ((1_u64 << 53) as f64) - 0.5
    };
    let mut a = Array2::zeros((n, n));
    for i in 0..n {
        for j in 0..=i {
            let x = next();
            a[[i, j]] = x;
            a[[j, i]] = x;
        }
    }
    a
}

#[test]
fn the_identity_has_one_cluster_and_any_orthonormal_basis_is_valid() {
    let a = Array2::<f64>::eye(7);
    let e = solve(&a);
    let reference = Reference {
        values: vec![1.0; 7],
        vectors: Some(Array2::eye(7)),
    };
    let r = measure(&a, &e, &reference);
    check("identity", r);
    // The whole space is one cluster with no gap to anything: nothing is compared by axis.
    assert_eq!(r.clusters_compared, 1);
}

#[test]
fn the_whole_space_projector_allows_roundoff_in_an_orthonormal_rotation() {
    let a = Array2::eye(2);
    let c = std::f64::consts::FRAC_1_SQRT_2;
    let e = Eig {
        values: vec![1.0; 2],
        vectors: array![[c, -c], [c, c]],
    };
    let reference = Reference {
        values: vec![1.0; 2],
        vectors: Some(a.clone()),
    };
    let r = measure(&a, &e, &reference);
    assert!(r.subspace > 0.0, "the rotated projector has roundoff");
    check("rotated identity", r);
}

#[test]
fn a_multiple_of_the_identity_plus_a_tiny_perturbation_stays_orthonormal_and_close() {
    let n = 9;
    for (c, delta) in [(1.0, 1e-14), (-3.0, 1e-12), (1e10, 1e-6)] {
        let e_matrix = lcg_symmetric(n, 99);
        let a = Array2::from_shape_fn((n, n), |(i, j)| {
            (if i == j { c } else { 0.0 }) + delta * e_matrix[[i, j]]
        });
        let e = solve(&a);
        let reference_bound = delta * n as f64 * max_abs(&e_matrix);
        // Weyl: every eigenvalue is within the perturbation's norm of `c`.
        for &l in &e.values {
            assert!(
                (l - c).abs() <= reference_bound + 4.0 * n as f64 * EPS * c.abs(),
                "c = {c}, delta = {delta}: {l}"
            );
        }
        let (residual, reconstruction) = residual_and_reconstruction(&a, &e);
        assert!(orthogonality(&e.vectors) <= C_ORTHO, "c = {c}");
        assert!(
            residual <= C_RESIDUAL && reconstruction <= C_RESIDUAL,
            "c = {c}"
        );
    }
}

#[test]
fn a_rank_deficient_psd_matrix_keeps_its_zero_cluster_orthonormal() {
    // Rank 4 of 12: eight eigenvalues at rounding level, which must still come with an
    // orthonormal basis and a residual at the bound, and no negative value beyond rounding.
    let x = lcg_symmetric(12, 7).slice(ndarray::s![.., ..4]).to_owned();
    let a = x.dot(&x.t());
    let e = solve(&a);
    let scale = e.values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    assert!(
        e.values[..8]
            .iter()
            .all(|v| v.abs() <= C_EIGENVALUE * 12.0 * EPS * scale)
    );
    assert!(e.values[8..].iter().all(|&v| v > 100.0 * EPS * scale));
    let (residual, reconstruction) = residual_and_reconstruction(&a, &e);
    assert!(orthogonality(&e.vectors) <= C_ORTHO);
    assert!(residual <= C_RESIDUAL && reconstruction <= C_RESIDUAL);
}

#[test]
fn graded_diagonal_matrices_keep_every_eigenvalue_exactly() {
    // Diagonal and graded over 12 and 30 orders of magnitude, in a shuffled order: the
    // eigenvalues are the diagonal, as a multiset, exactly.
    for orders in [12, 30] {
        let n = 16;
        let diagonal: Vec<f64> = (0..n)
            .map(|k| 10f64.powf(-(orders as f64) * (k as f64) / (n - 1) as f64))
            .collect();
        let shuffled: Vec<f64> = (0..n).map(|i| diagonal[(i * 7 + 3) % n]).collect();
        let a = Array2::from_diag(&Array1::from(shuffled.clone()));
        let e = solve(&a);
        check_exact_diagonal_pairs(&shuffled, &e);
    }
}

#[test]
fn a_dense_graded_spectrum_is_resolved_to_the_norm_not_better() {
    // Both LAPACK fixtures span 12 and 30 orders: the large eigenvalues must be right, and
    // the tiny ones are only known to the bound (everything below the bound is "zero").
    for (name, a, reference) in lapack_cases() {
        if !name.starts_with("graded") {
            continue;
        }
        let e = solve(&a);
        check(name, measure(&a, &e, &reference));
        let scale = reference.values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let floor = C_EIGENVALUE * a.nrows() as f64 * EPS * scale;
        for (got, want) in e.values.iter().zip(&reference.values) {
            assert!((got - want).abs() <= floor, "{name}: {got} against {want}");
        }
    }
}

#[test]
fn an_indefinite_matrix_is_bounded_by_the_largest_absolute_eigenvalue() {
    // Signed lambda_max would be the wrong scale here: the negative end dominates.
    let n = 14;
    let mut a = lcg_symmetric(n, 5);
    for i in 0..n {
        a[[i, i]] -= 9.0;
    }
    let e = solve(&a);
    let (residual, reconstruction) = residual_and_reconstruction(&a, &e);
    assert!(e.values[0] < -8.0 && e.values[n - 1] < 0.0);
    assert!(orthogonality(&e.vectors) <= C_ORTHO);
    assert!(residual <= C_RESIDUAL && reconstruction <= C_RESIDUAL);
}

#[test]
fn scaling_by_exact_powers_of_two_changes_nothing_that_is_dimensionless() {
    // The same matrices scaled by 2^k: orthogonality, residual and reconstruction are
    // measured in their own units, so they must meet the same bounds; eigenvalues must
    // equal the scaled reference to the same relative bound; subspaces must still match.
    // What is NOT required: bitwise equality of the vectors between scales.
    let picks = [
        "lapack_dense_10",
        "lapack_indefinite_25",
        "lapack_clustered_24",
        "toeplitz_25_(0,1)",
    ];
    for (name, a, reference) in suite() {
        if !picks.contains(&name.as_str()) {
            continue;
        }
        for k in [-500, -200, -60, 60, 200, 500] {
            let scaled = a.mapv(|x| times_pow2(x, k));
            let reference_scaled = Reference {
                values: reference.values.iter().map(|&v| times_pow2(v, k)).collect(),
                vectors: reference.vectors.clone(),
            };
            let e = solve(&scaled);
            check(
                &format!("{name} x 2^{k}"),
                measure(&scaled, &e, &reference_scaled),
            );
        }
    }
}

#[test]
fn zero_one_by_one_and_two_by_two_are_exact_where_they_can_be() {
    let zero = Array2::<f64>::zeros((4, 4));
    let e = solve(&zero);
    assert_eq!(e.values, vec![0.0; 4]);
    assert!(orthogonality(&e.vectors) <= C_ORTHO);

    let single = array![[-3.5]];
    let e = solve(&single);
    assert_eq!(e.values, vec![-3.5]);
    assert_eq!(e.vectors[[0, 0]].abs(), 1.0);

    let a = array![[2.0, 0.0], [0.0, -1.0]];
    let e = solve(&a);
    assert_eq!(e.values, vec![-1.0, 2.0]);
}

#[test]
fn matrices_that_are_already_diagonal_in_any_order_come_back_exactly() {
    // A design requirement of the replacement (a diagonal matrix needs no work and loses
    // nothing): the values are the diagonal as a multiset, exactly, and the vectors are
    // signed coordinate axes. The order the solver returns them in is not pinned.
    let diagonal = [5.0, -2.0, 0.0, 3.25, -2.0, 1e-300, 7.0];
    let a = Array2::from_diag(&Array1::from(diagonal.to_vec()));
    check_exact_diagonal_pairs(&diagonal, &solve(&a));
}

#[test]
#[should_panic(expected = "eigenvalue must match the selected diagonal entry")]
fn the_exact_diagonal_check_rejects_swapped_eigenvalues() {
    let e = Eig {
        values: vec![-1.0, 2.0],
        vectors: Array2::eye(2),
    };
    check_exact_diagonal_pairs(&[2.0, -1.0], &e);
}

#[test]
fn matrices_that_are_already_tridiagonal_are_solved_to_their_closed_forms() {
    // Covered through the Toeplitz and path-Laplacian references in the suite; this adds a
    // tridiagonal with a zero off-diagonal in the middle (two decoupled blocks), whose
    // eigenvalues are the union of the blocks'.
    let n = 10;
    let mut a = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        a[[i, i]] = 2.0;
        if i + 1 < n && i != 4 {
            a[[i, i + 1]] = -1.0;
            a[[i + 1, i]] = -1.0;
        }
    }
    let (_, left) = toeplitz(5, 2.0, -1.0);
    let mut want = left.values.clone();
    want.extend(left.values);
    want.sort_by(f64::total_cmp);
    let e = solve(&a);
    assert!(eigenvalue_error(&e.values, &want) <= C_EIGENVALUE);
    let (residual, reconstruction) = residual_and_reconstruction(&a, &e);
    assert!(orthogonality(&e.vectors) <= C_ORTHO);
    assert!(residual <= C_RESIDUAL && reconstruction <= C_RESIDUAL);
}

#[test]
fn the_input_may_be_in_any_memory_layout_and_the_result_does_not_change() {
    for (name, a, _) in suite().into_iter().take(8) {
        let (n, _) = a.dim();
        let mut column_major = Array2::<f64>::zeros((n, n).f());
        column_major.assign(&a);
        assert!(
            !column_major.is_standard_layout() || n == 1,
            "{name}: test input must not be standard layout"
        );
        let (vals_a, vecs_a) = symmetric_eigen(a.clone()).expect("converges");
        let (vals_f, vecs_f) = symmetric_eigen(column_major).expect("converges");
        let same = |x: &Array1<f64>, y: &Array1<f64>| {
            x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits())
        };
        assert!(
            same(&vals_a, &vals_f),
            "{name}: eigenvalues depend on the layout"
        );
        assert!(
            vecs_a
                .iter()
                .zip(vecs_f.iter())
                .all(|(p, q)| p.to_bits() == q.to_bits()),
            "{name}: eigenvectors depend on the layout"
        );
    }
}

#[test]
fn an_eigenvector_matrix_that_is_not_symmetric_exposes_a_transposition_error() {
    // A = Q diag(1, 2, 4, 8) Q^T with Q a product of three plane rotations: Q is far from
    // symmetric, so a solver that returned V^T, or a Q built transposed, fails the residual
    // and the axis comparison, which a symmetric-looking V would hide.
    let rotate = |n: usize, i: usize, j: usize, angle: f64| {
        let (s, c) = angle.sin_cos();
        let mut g = Array2::<f64>::eye(n);
        g[[i, i]] = c;
        g[[j, j]] = c;
        g[[i, j]] = -s;
        g[[j, i]] = s;
        g
    };
    let q = rotate(4, 0, 1, 0.7)
        .dot(&rotate(4, 1, 2, 1.1))
        .dot(&rotate(4, 2, 3, 0.4));
    let asymmetry = max_abs(&(&q - &q.t()));
    assert!(
        asymmetry > 0.3,
        "the test's Q is too symmetric: {asymmetry}"
    );
    let lambda = array![1.0, 2.0, 4.0, 8.0];
    let a = q.dot(&Array2::from_diag(&lambda)).dot(&q.t());
    let a = (&a + &a.t()) * 0.5;
    let e = solve(&a);
    let reference = Reference {
        values: lambda.to_vec(),
        vectors: Some(q),
    };
    let r = measure(&a, &e, &reference);
    check("rotated", r);
    assert_eq!(r.clusters_compared, 4);
    // And V^T would not pass.
    let transposed = Eig {
        values: e.values.clone(),
        vectors: e.vectors.t().to_owned(),
    };
    let (residual, _) = residual_and_reconstruction(&a, &transposed);
    assert!(
        residual > C_RESIDUAL,
        "a transposed V must fail the residual check"
    );
}

#[test]
fn a_nan_entry_never_returns_a_finite_result() {
    // Callers reject non-finite input before the solver runs. What must hold if one
    // reaches it is that the answer is not a finite, plausible eigendecomposition.
    for (i, j) in [(1, 3), (2, 2), (0, 4)] {
        let mut a = lcg_symmetric(5, 3);
        a[[i, j]] = f64::NAN;
        a[[j, i]] = f64::NAN;
        match symmetric_eigen(a) {
            Err(NoConvergence) => {}
            Ok((values, vectors)) => assert!(
                values.iter().chain(vectors.iter()).any(|v| !v.is_finite()),
                "NaN at ({i}, {j}): a finite result"
            ),
        }
    }
}

/// **Not satisfied by v0.4.1's Jacobi**, which ignores an infinite off-diagonal entry in its
/// scale and stopping test, stops at once and returns the diagonal and the identity. The
/// replacement rejects it (design note section 2: `NonFinite`). Written now, against
/// today's interface, so it activates with the swap.
#[test]
#[ignore = "activates with raso-6vt B: v0.4.1 returns finite garbage for an infinite entry"]
fn an_infinite_entry_is_an_error() {
    for bad in [f64::INFINITY, f64::NEG_INFINITY] {
        let mut a = lcg_symmetric(5, 3);
        a[[1, 3]] = bad;
        a[[3, 1]] = bad;
        assert!(symmetric_eigen(a).is_err(), "{bad}");
    }
}

// ------------------------------------------------------------------ today's behaviour, recorded

mod todays_behaviour {
    use super::*;

    /// Codex's demonstration: `[[H, H/2, 0], [H/2, H, 0], [0, 0, t]]` with `H = 2^400` and
    /// `t = 2^-900` returns `t` exactly. **A requirement of the replacement's design**
    /// (global scaling must not erase a decoupled tiny block); recorded here as what
    /// v0.4.1 does.
    #[test]
    fn a_decoupled_tiny_block_survives_beside_a_huge_one() {
        let h = pow2(400);
        let t = pow2(-900);
        let a = array![[h, h / 2.0, 0.0], [h / 2.0, h, 0.0], [0.0, 0.0, t]];
        let (values, vectors) = symmetric_eigen(a).expect("converges");
        let tiny = values
            .iter()
            .position(|&v| v.to_bits() == t.to_bits())
            .expect("t is returned exactly");
        assert_eq!(vectors[[2, tiny]].abs(), 1.0);
        let mut big: Vec<f64> = values
            .iter()
            .copied()
            .filter(|v| v.to_bits() != t.to_bits())
            .collect();
        big.sort_by(f64::total_cmp);
        assert!((big[0] - 0.5 * h).abs() <= 4.0 * EPS * h);
        assert!((big[1] - 1.5 * h).abs() <= 4.0 * EPS * h);
    }

    /// `[[1, 1e-16], [1e-16, 2e-32]]`: the true smaller eigenvalue is about `1e-32`; Jacobi
    /// stops on its global absolute threshold without rotating and returns the diagonal's
    /// `2e-32`. **A known limitation of v0.4.1's Jacobi, expected to change with the
    /// replacement; not a requirement.** When it changes, this test is the one to update,
    /// with the reason.
    #[test]
    fn known_jacobi_limitation_a_tiny_eigenvalue_is_read_off_the_diagonal() {
        let a = array![[1.0, 1e-16], [1e-16, 2e-32]];
        let (values, _) = symmetric_eigen(a).expect("converges");
        let smallest = values.iter().copied().fold(f64::INFINITY, f64::min);
        assert_eq!(smallest.to_bits(), 2e-32_f64.to_bits(), "today's value");
        // The exact answer, for the record: lambda = 1e-32 (to leading order).
        let exact = 1e-32;
        assert!((smallest - exact).abs() > 0.5 * exact);
    }
}

// ------------------------------------------------------------------ stop behaviour

fn count_events(a: &Array2<f64>) -> usize {
    let mut events = 0;
    {
        let mut checkpoints = Checkpoints::new(Watch(|_: &Progress| {
            events += 1;
            ControlFlow::Continue(())
        }));
        assert!(symmetric_eigen_observed(a.clone(), &mut checkpoints).is_ok());
    }
    events
}

type Solved = (Array1<f64>, Array2<f64>);

/// Run the observed solve, returning `Break` on the event with this index; and how many
/// events the observer saw.
fn stopped_at(a: &Array2<f64>, index: usize) -> (Result<Solved, Inner<NoConvergence>>, usize) {
    let mut seen = 0;
    let result = {
        let mut checkpoints = Checkpoints::new(Watch(|_: &Progress| {
            seen += 1;
            if seen == index + 1 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        }));
        symmetric_eigen_observed(a.clone(), &mut checkpoints)
    };
    (result, seen)
}

#[test]
fn a_stop_at_the_first_a_middle_and_the_last_event_returns_halt_and_no_result() {
    let a = lcg_symmetric(9, 21);
    let events = count_events(&a);
    assert!(events >= 3, "need several events to stop at; got {events}");
    for index in [0, events / 2, events - 1] {
        let (result, seen) = stopped_at(&a, index);
        assert!(
            matches!(result, Err(Inner::Halt)),
            "stop at event {index} of {events}"
        );
        assert_eq!(
            seen,
            index + 1,
            "the observer is never called after it stops"
        );
    }
}

#[test]
fn a_stop_at_every_event_halts_there() {
    let a = lcg_symmetric(6, 8);
    let events = count_events(&a);
    assert!(events > 0, "the nontrivial solve must report progress");
    for index in 0..events {
        let (result, seen) = stopped_at(&a, index);
        assert!(matches!(result, Err(Inner::Halt)), "event {index}");
        assert_eq!(seen, index + 1);
    }
}

#[test]
fn a_continue_observer_changes_nothing_not_one_bit() {
    for (name, a, _) in suite().into_iter().take(16) {
        let silent = symmetric_eigen(a.clone()).expect("converges");
        let mut checkpoints = Checkpoints::new(Watch(|_: &Progress| ControlFlow::Continue(())));
        let observed = symmetric_eigen_observed(a, &mut checkpoints)
            .map_err(|_| ())
            .expect("converges");
        assert!(
            silent
                .0
                .iter()
                .zip(&observed.0)
                .all(|(p, q)| p.to_bits() == q.to_bits()),
            "{name}: eigenvalues differ between silent and observed"
        );
        assert!(
            silent
                .1
                .iter()
                .zip(observed.1.iter())
                .all(|(p, q)| p.to_bits() == q.to_bits()),
            "{name}: eigenvectors differ between silent and observed"
        );
    }
}

#[test]
fn a_panicking_observer_leaves_nothing_behind_and_the_next_solve_is_unchanged() {
    let a = lcg_symmetric(8, 33);
    let clean = symmetric_eigen(a.clone()).expect("converges");
    let events = count_events(&a);
    for index in [0, events / 2, events - 1] {
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            let mut seen = 0;
            let mut checkpoints = Checkpoints::new(Watch(|_: &Progress| {
                seen += 1;
                assert!(seen != index + 1, "the observer panics at event {index}");
                ControlFlow::Continue(())
            }));
            symmetric_eigen_observed(a.clone(), &mut checkpoints)
                .map_err(|_| ())
                .map(|_| ())
        }));
        assert!(outcome.is_err(), "the panic propagates (event {index})");
        let again = symmetric_eigen(a.clone()).expect("converges");
        assert!(
            clean
                .0
                .iter()
                .zip(&again.0)
                .all(|(p, q)| p.to_bits() == q.to_bits())
                && clean
                    .1
                    .iter()
                    .zip(again.1.iter())
                    .all(|(p, q)| p.to_bits() == q.to_bits()),
            "a solve after a panic at event {index} differs from a clean one"
        );
    }
}

// ------------------------------------------------------------------ determinism

fn digest_of(a: &Array2<f64>) -> u64 {
    let (values, vectors) = symmetric_eigen(a.clone()).expect("converges");
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for bits in values.iter().chain(vectors.iter()).map(|v| v.to_bits()) {
        for byte in bits.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
    }
    hash
}

#[test]
fn repeated_calls_are_bitwise_equal() {
    for (name, a, _) in suite().into_iter().take(20) {
        let first = digest_of(&a);
        for _ in 0..3 {
            assert_eq!(digest_of(&a), first, "{name}");
        }
    }
}

/// One digest of the solver's output over the whole suite. The two feature
/// configurations must print the same digest on the same platform; `cargo test` cannot
/// compare across builds, so `make test-eigen-parity` runs this in both and compares:
/// `cargo test --lib eigen_digest -- --ignored --nocapture`.
#[test]
#[ignore = "printed and compared across feature configurations by `make test-eigen-parity`"]
fn eigen_digest_for_feature_parity() {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for (_, a, _) in suite() {
        hash ^= digest_of(&a);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    println!("EIGEN-DIGEST {hash:016x}");
}

// ------------------------------------------------------------------ margins

#[test]
#[ignore = "prints the margins recorded in the pull request"]
fn report_margins() {
    let mut jacobi = Ratios::default();
    let mut lapack = Ratios::default();
    let mut rows = Vec::new();
    for (name, a, reference) in suite() {
        let e = solve(&a);
        let r = measure(&a, &e, &reference);
        rows.push((name, r));
        let worst = |x: &mut Ratios, r: Ratios| {
            x.ortho = x.ortho.max(r.ortho);
            x.residual = x.residual.max(r.residual);
            x.reconstruction = x.reconstruction.max(r.reconstruction);
            x.eigenvalue = x.eigenvalue.max(r.eigenvalue);
            x.subspace = x.subspace.max(r.subspace);
        };
        worst(&mut jacobi, r);
        if let Some(vectors) = reference.vectors.clone() {
            let lap = Eig {
                values: reference.values.clone(),
                vectors,
            };
            worst(&mut lapack, measure(&a, &lap, &reference));
        }
    }
    for (name, r) in &rows {
        println!(
            "{name:34} ortho {:6.2} resid {:6.2} recon {:6.2} eig {:6.2} subsp {:6.2} (clusters compared {})",
            r.ortho, r.residual, r.reconstruction, r.eigenvalue, r.subspace, r.clusters_compared
        );
    }
    println!("JACOBI worst  {jacobi:?}");
    println!("LAPACK worst  {lapack:?}");
    println!(
        "constants     ortho {C_ORTHO} resid {C_RESIDUAL} eig {C_EIGENVALUE} subsp {C_SUBSPACE}; \
         margin = constant / worst"
    );
}
