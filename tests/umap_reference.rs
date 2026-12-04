//! Reference tests for UMAP against umap-learn 0.6.0 defaults (the legacy
//! pipeline; 0.5.12 is bitwise identical on these fixtures), plus cases ported
//! from umap-learn's tests (BSD-3-Clause). See docs/tests-umap.md and
//! THIRD_PARTY_NOTICES.

mod reference_support;

use ndarray::{Array2, Axis, array};
use raso::projection::umap::graph::fuzzy_simplicial_set;
use raso::projection::umap::nn::knn_search;
use raso::projection::umap::{DistanceMetric, UmapError};
use raso::projection::{SpectralEmbedding, Umap, UmapInit};
use reference_support::quality::{check_measures, measure, within_margin};
use reference_support::*;
use serde_json::Value;
use std::sync::OnceLock;

struct Fits {
    trustworthiness: Vec<f64>,
    preservation: Vec<f64>,
}

fn fits(fixture: &Value, init: UmapInit) -> Fits {
    let x = matrix(&fixture["data"]);
    let one = |seed: u64| {
        let y = Umap::new()
            .init(init)
            .random_state(seed)
            .fit_transform(x.view())
            .expect("fit");
        measure(&x, &y, count(fixture, "neighbors"))
    };
    let results: Vec<_> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..10).map(|seed| scope.spawn(move || one(seed))).collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("fit thread"))
            .collect()
    });
    Fits {
        trustworthiness: results.iter().map(|m| m.trustworthiness).collect(),
        preservation: results.iter().map(|m| m.preservation).collect(),
    }
}

/// Margin rule, as for t-SNE and PaCMAP: the mean of 10 raso seeds within one
/// observed range of 20 reference seeds around their mean.
fn quality(shared: &(Value, Fits, Fits), reference: &str, measure_name: &str) {
    let (f, spectral, random) = shared;
    let ours = match reference {
        "reference_spectral_init" => spectral,
        "reference_random_init" => random,
        other => panic!("unknown reference {other}"),
    };
    let values = match measure_name {
        "trustworthiness" => &ours.trustworthiness,
        _ => &ours.preservation,
    };
    within_margin(measure_name, values, &f[reference][measure_name]);
}

macro_rules! dataset {
    ($name:ident $(, st #[$a:meta])? $(, sp #[$b:meta])? $(, rt #[$c:meta])? $(, rp #[$d:meta])?) => {
        mod $name {
            use super::*;
            const F: &str = include_str!(concat!("fixtures/umap/", stringify!($name), ".json"));
            const OLD: &str = include_str!(concat!("fixtures/umap/", stringify!($name), ".0512.json"));

            fn shared() -> &'static (Value, Fits, Fits) {
                static CACHE: OnceLock<(Value, Fits, Fits)> = OnceLock::new();
                CACHE.get_or_init(|| {
                    let fixture = load(F);
                    let spectral = fits(&fixture, UmapInit::Spectral);
                    let random = fits(&fixture, UmapInit::Random);
                    (fixture, spectral, random)
                })
            }

            #[test]
            fn reference_releases_agree_and_measures_reproduce() {
                let (new, old) = (load(F), load(OLD));
                for key in ["reference_spectral_init", "reference_random_init", "example_embedding"] {
                    assert_eq!(new[key], old[key], "{key}");
                }
                check_measures(&new);
            }

            #[test]
            $(#[$a])?
            fn trustworthiness_matches_the_default_reference() {
                quality(shared(), "reference_spectral_init", "trustworthiness");
            }

            #[test]
            $(#[$b])?
            fn preservation_matches_the_default_reference() {
                quality(shared(), "reference_spectral_init", "preservation");
            }

            #[test]
            $(#[$c])?
            fn trustworthiness_matches_the_random_start_reference() {
                quality(shared(), "reference_random_init", "trustworthiness");
            }

            #[test]
            $(#[$d])?
            fn preservation_matches_the_random_start_reference() {
                quality(shared(), "reference_random_init", "preservation");
            }
        }
    };
}

dataset!(blobs);
dataset!(s_curve);
dataset!(nested);

// ---------------------------------------------------------------- ported cases
// https://github.com/lmcinnes/umap/tree/release-0.6.0/umap/tests (BSD-3-Clause)

fn inputs() -> Value {
    load(include_str!("fixtures/umap/upstream_inputs.json"))
}

/// `iris`, split by upstream's `iris_selection` (true rows are used to fit).
fn iris_split() -> (Array2<f64>, Array2<f64>) {
    let v = inputs();
    let iris = matrix(&v["iris"]);
    let chosen: Vec<bool> = v["iris_selection"]
        .as_array()
        .expect("flags")
        .iter()
        .map(|b| b.as_bool().expect("flag"))
        .collect();
    let rows = |want: bool| {
        (0..iris.nrows())
            .filter(|&i| chosen[i] == want)
            .collect::<Vec<_>>()
    };
    (
        iris.select(Axis(0), &rows(true)),
        iris.select(Axis(0), &rows(false)),
    )
}

fn iris_model() -> Umap {
    Umap::new().n_neighbors(10).min_dist(0.01).random_state(42)
}

/// `test_umap_trustworthiness_on_iris`.
#[test]
fn umap_trustworthiness_on_iris() {
    let iris = matrix(&inputs()["iris"]);
    let y = iris_model().fit_transform(iris.view()).unwrap();
    let t = measure(&iris, &y, 10).trustworthiness;
    assert!(t >= 0.97, "trustworthiness {t}");
}

/// `test_umap_transform_on_iris`.
#[test]
fn umap_transform_on_iris() {
    let (train, held_out) = iris_split();
    let model = iris_model();
    let model = model.fit(train.view()).unwrap();
    let y = model.transform(held_out.view()).unwrap();
    let t = measure(&held_out, &y, 10).trustworthiness;
    assert!(t >= 0.75, "trustworthiness {t}");
}

/// `test_umap_transform_embedding_stability`.
#[test]
fn umap_transform_leaves_the_fitted_embedding_alone() {
    let (train, _) = iris_split();
    let model = iris_model();
    let model = model.fit(train.view()).unwrap();
    let before = model.embedding().clone();
    let other = normal(train.nrows(), train.ncols(), 121);
    model.transform(other.view()).unwrap();
    assert_eq!(model.embedding(), &before);
}

/// `test_umap_trustworthiness_random_init`.
#[test]
fn umap_trustworthiness_on_uniform_data() {
    let x = matrix(&inputs()["nn_data"]);
    let y = Umap::new()
        .n_neighbors(10)
        .min_dist(0.01)
        .init(UmapInit::Random)
        .random_state(42)
        .n_epochs(200)
        .fit_transform(x.view())
        .unwrap();
    let t = measure(&x, &y, 10).trustworthiness;
    assert!(t >= 0.8, "trustworthiness {t}");
}

fn adjusted_rand(a: &[usize], b: &[usize]) -> f64 {
    let pairs = |n: usize| (n * n.saturating_sub(1)) as f64 / 2.0;
    let k = 1 + a.iter().chain(b).copied().max().unwrap_or(0);
    let mut table = Array2::<usize>::zeros((k, k));
    for (&i, &j) in a.iter().zip(b) {
        table[[i, j]] += 1;
    }
    let both: f64 = table.iter().map(|&n| pairs(n)).sum();
    let rows: f64 = table.rows().into_iter().map(|r| pairs(r.sum())).sum();
    let columns: f64 = table.columns().into_iter().map(|c| pairs(c.sum())).sum();
    let expected = rows * columns / pairs(a.len());
    (both - expected) / ((rows + columns) / 2.0 - expected)
}

/// `test_blobs_cluster`. Upstream draws unseeded blobs; these are seeded. The
/// embedding is clustered with raso's KMeans.
#[test]
fn umap_blobs_stay_clustered() {
    use raso::cluster::KMeans;
    let centers = normal(5, 10, 122) * 6.0;
    let noise = normal(500, 10, 123);
    let truth: Vec<usize> = (0..500).map(|i| i % 5).collect();
    let x = Array2::from_shape_fn((500, 10), |(i, j)| centers[[i % 5, j]] + noise[[i, j]]);
    let y = Umap::new()
        .n_epochs(100)
        .random_state(0)
        .fit_transform(x.view())
        .unwrap();
    let labels = KMeans::new().n_clusters(5).fit_predict(y.view()).unwrap();
    let labels: Vec<usize> = labels.iter().map(|&l| l as usize).collect();
    let score = adjusted_rand(&truth, &labels);
    assert!(score >= 0.99, "adjusted Rand index {score}");
}

/// `test_umap_negative_min_dist` and `test_umap_negative_n_components`'
/// expressible neighbour: zero components.
#[test]
fn umap_negative_min_dist_and_zero_components_are_rejected() {
    let x = matrix(&inputs()["nn_data"]);
    assert!(Umap::new().min_dist(-1.0).fit(x.view()).is_err());
    assert!(Umap::new().n_components(0).fit(x.view()).is_err());
    assert!(Umap::new().n_neighbors(0).fit(x.view()).is_err());
}

/// `test_umap_bad_too_large_min_dist`: `min_dist` above `spread`.
#[test]
fn umap_min_dist_above_spread_is_rejected() {
    let x = matrix(&inputs()["nn_data"]);
    assert!(Umap::new().min_dist(2.0).n_epochs(5).fit(x.view()).is_err());
}

/// `test_umap_negative_learning_rate`.
#[test]
fn umap_negative_learning_rate_is_rejected() {
    let x = matrix(&inputs()["nn_data"]);
    assert!(
        Umap::new()
            .learning_rate(-1.5)
            .n_epochs(5)
            .fit(x.view())
            .is_err()
    );
}

/// From `test_bad_transform_data`, which fits one row and expects the later
/// transform to fail. umap-learn 0.6.0 fits whenever `n_neighbors >= n_samples`:
/// it warns and truncates to `n - 1`, and returns zeros for a single row
/// (<https://github.com/lmcinnes/umap/blob/release-0.6.0/umap/umap_.py#L3622-L3640>).
/// raso intentionally stays strict (`TooManyNeighbors`). Conversion: pass
/// `n_neighbors = n - 1`.
#[test]
fn umap_n_neighbors_at_or_above_sample_count_is_rejected() {
    let outcome = |k: usize, x: &Array2<f64>| {
        Umap::new()
            .n_neighbors(k)
            .n_epochs(5)
            .fit(x.view())
            .map(|_| ())
    };
    let rejected = |n_neighbors, n_samples| {
        Err(UmapError::TooManyNeighbors {
            n_neighbors,
            n_samples,
        })
    };
    assert_eq!(outcome(15, &array![[1.0, 1.0, 1.0, 1.0]]), rejected(15, 1));
    let x = normal(10, 4, 124);
    for k in [10, 15] {
        assert_eq!(outcome(k, &x), rejected(k, 10));
    }
    assert_eq!(outcome(9, &x), Ok(()));
}

// ------------------------------------------ spectral start on symmetric input
// Inputs whose wanted eigenvectors an iterative solver can miss. The expected
// answers are exact consequences of symmetry, and a dense NumPy decomposition of
// umap-learn's fuzzy graph agrees. They do not come from umap-learn's own start,
// which misses these modes (`fixtures/umap/symmetric_starts.json` records both).

/// `n_epochs(0)` leaves the initialisation as the embedding.
fn start(x: &Array2<f64>, neighbours: usize, components: usize) -> Array2<f64> {
    Umap::new()
        .n_neighbors(neighbours)
        .n_components(components)
        .n_epochs(0)
        .random_state(0)
        .fit_transform(x.view())
        .expect("fit")
}

fn circle(n: usize) -> Array2<f64> {
    Array2::from_shape_fn((n, 2), |(i, j)| {
        let angle = std::f64::consts::TAU * i as f64 / n as f64;
        if j == 0 { angle.cos() } else { angle.sin() }
    })
}

/// Fraction of a column's centred energy in the sine/cosine frequencies
/// `1..=highest` around a circle of `column.len()` points.
fn low_frequency_fraction(column: ndarray::ArrayView1<f64>, highest: usize) -> f64 {
    let n = column.len();
    let centred = &column - column.mean().unwrap();
    let mut kept = 0.0;
    for frequency in 1..=highest {
        let (mut cos, mut sin) = (0.0, 0.0);
        for (i, v) in centred.iter().enumerate() {
            let angle = std::f64::consts::TAU * (frequency * i % n) as f64 / n as f64;
            cos += v * angle.cos();
            sin += v * angle.sin();
        }
        // The Nyquist frequency of an even circle has a cosine only.
        let norm = if 2 * frequency == n { 1.0 } else { 2.0 };
        kept += (cos * cos + sin * sin) * norm / n as f64;
    }
    kept / centred.dot(&centred)
}

/// The two smallest nontrivial eigenvectors of a cycle are the first sine and
/// cosine, so both columns of the start lie in the first frequency.
fn circle_start_is_the_first_frequency(sizes: &[usize]) {
    let mut wrong = Vec::new();
    for &n in sizes {
        let y = start(&circle(n), 2, 2);
        let fractions: Vec<f64> = y
            .columns()
            .into_iter()
            .map(|c| low_frequency_fraction(c, 1))
            .collect();
        if fractions.iter().any(|&f| f < 0.999) {
            wrong.push(format!("n={n}: {fractions:?}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn spectral_start_of_a_small_circle() {
    circle_start_is_the_first_frequency(&[60, 100]);
}

#[test]
fn spectral_start_of_a_large_circle() {
    circle_start_is_the_first_frequency(&[101, 102, 128, 200, 400, 1000]);
}

/// Two mirrored irregular chains on a line, `gap` apart.
fn chains(half: usize, gap: f64) -> Array2<f64> {
    let mut at = gap / 2.0;
    let positions: Vec<f64> = (0..half)
        .map(|i| {
            let here = at;
            at += 1.0 + ((17 * i) % 31) as f64 / 31.0;
            here
        })
        .collect();
    Array2::from_shape_fn((2 * half, 1), |(i, _)| {
        if i < half {
            -positions[i]
        } else {
            positions[i - half]
        }
    })
}

/// The first nontrivial mode of two weakly joined mirror images separates them:
/// it changes sign under the mirror (which maps point `i` to `i + half`).
fn chain_start_separates_the_chains(sizes: &[usize]) {
    let fixture = load(include_str!("fixtures/umap/symmetric_starts.json"));
    let mut wrong = Vec::new();
    for &n in sizes {
        let recorded = fixture["chains"]
            .as_array()
            .expect("runs")
            .iter()
            .find(|r| count(r, "n") == n)
            .expect("size is in the fixture");
        assert!(numbers(&recorded["dense"])[0] > 0.999);
        let y = start(&chains(n / 2, real(&fixture, "gap")), 3, 2);
        let column = &y.column(0) - y.column(0).mean().unwrap();
        let odd: f64 = (0..n)
            .map(|i| ((column[i] - column[(i + n / 2) % n]) / 2.0).powi(2))
            .sum();
        let fraction = odd / column.dot(&column);
        if fraction < 0.999 {
            wrong.push(format!("n={n}: antisymmetric fraction {fraction:e}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn spectral_start_separates_short_mirrored_chains() {
    chain_start_separates_the_chains(&[80, 100]);
}

#[test]
fn spectral_start_separates_long_mirrored_chains() {
    chain_start_separates_the_chains(&[120, 160, 200]);
}

/// `components` eigenvectors of an `n`-cycle span frequencies up to
/// `components / 2`, rounded up. A uniform random start spreads about evenly
/// over all of them.
fn circle_start_stays_in_low_frequencies(n: usize, components: usize) {
    let y = start(&circle(n), 2, components);
    let least = y
        .columns()
        .into_iter()
        .map(|c| low_frequency_fraction(c, components.div_ceil(2)))
        .fold(1.0, f64::min);
    assert!(
        least > 0.999,
        "n={n}, {components} columns: fraction {least}"
    );
}

#[test]
fn spectral_start_with_nearly_as_many_dimensions_as_points() {
    circle_start_stays_in_low_frequencies(100, 49);
}

/// Above the dense solver's size: 51 dimensions of a 102-cycle exhaust the
/// space the solver searches. The spectral start must be used, not a fallback.
#[test]
fn spectral_start_when_the_basis_exhausts_the_space() {
    circle_start_stays_in_low_frequencies(102, 51);
    let model = Umap::new()
        .n_neighbors(2)
        .n_components(51)
        .n_epochs(0)
        .random_state(0);
    let model = model.fit(circle(102).view()).expect("fit");
    assert_eq!(model.init_used(), UmapInit::Spectral);
}

/// Two components under `n_neighbors = 2`: a circle of twenty points and three
/// points far away.
fn circle_and_a_distant_triple() -> Array2<f64> {
    let ring = circle(20);
    let far = array![[100.0, 100.0], [101.0, 100.0], [100.0, 101.5]];
    ndarray::concatenate(Axis(0), &[ring.view(), far.view()]).expect("two columns")
}

/// Intended: a component too small for a spectral layout is placed at uniform
/// random coordinates, which is umap-learn 0.6.0's design rather than a solver
/// failure (spectral.py's multi-component layout,
/// <https://github.com/lmcinnes/umap/blob/release-0.6.0/umap/spectral.py>), so
/// `init_used` still reports `Spectral`. The large component keeps its spectral
/// start: the ring's first frequency.
#[test]
fn a_component_too_small_for_a_spectral_layout_is_placed_at_random() {
    let x = circle_and_a_distant_triple();
    let fit = |seed: u64| {
        let model = Umap::new().n_neighbors(2).n_epochs(0).random_state(seed);
        let y = model.fit_transform(x.view()).expect("fit");
        let model = model.fit(x.view()).expect("fit");
        assert_eq!(model.init_used(), UmapInit::Spectral);
        y
    };
    let (first, second) = (fit(0), fit(1));
    for y in [&first, &second] {
        for column in y.slice(ndarray::s![..20, ..]).columns() {
            let fraction = low_frequency_fraction(column, 1);
            assert!(fraction > 0.999, "ring fraction {fraction}");
        }
    }
    let moved = (&first.slice(ndarray::s![20.., ..]) - &second.slice(ndarray::s![20.., ..]))
        .iter()
        .fold(0.0_f64, |m, v| m.max(v.abs()));
    assert!(moved > 0.5, "the small component moved only {moved}");
}

// ------------------------------------------ nearly decomposed graphs
// Twenty six-point segments around a circle, joined only weakly. The graph's
// twenty smallest eigenvalues are tightly clustered, which an iterative solver
// has to separate within its budget.

/// Gaps between segments giving strongest joins of 8.2e-4 and 7e-5 of the largest
/// edge weight.
const GAPS: [f64; 2] = [20.0, 26.0];
const SEGMENTS: usize = 20;
const PER_SEGMENT: usize = 6;

/// Segments of six points at unit spacing, `gap` apart, around a circle. Exactly
/// symmetric under rotation by one segment, up to rounding.
fn segmented_ring(gap: f64) -> Array2<f64> {
    let period = (PER_SEGMENT - 1) as f64 + gap;
    let radius = SEGMENTS as f64 * period / std::f64::consts::TAU;
    Array2::from_shape_fn((SEGMENTS * PER_SEGMENT, 2), |(p, axis)| {
        let arc = (p / PER_SEGMENT) as f64 * period + (p % PER_SEGMENT) as f64;
        let angle = arc / radius;
        radius * if axis == 0 { angle.cos() } else { angle.sin() }
    })
}

/// The strongest edge between segments, relative to the strongest edge of the
/// fuzzy graph.
fn strongest_join(x: &Array2<f64>) -> f64 {
    let neighbours = knn_search(x.view(), PER_SEGMENT, DistanceMetric::Euclidean);
    let graph = fuzzy_simplicial_set(&neighbours, PER_SEGMENT);
    let largest = graph.edges.iter().fold(0.0_f64, |m, e| m.max(e.2));
    graph
        .edges
        .iter()
        .filter(|(i, j, _)| i / PER_SEGMENT != j / PER_SEGMENT)
        .fold(0.0_f64, |m, &(_, _, w)| m.max(w / largest))
}

const EPOCHS: usize = 20_000;

/// The spectral start itself. Edges below `max / n_epochs` are pruned first, so
/// many epochs keep the weak joins, and a learning rate of zero leaves the start
/// where it is.
fn unpruned_start(x: &Array2<f64>, components: usize) -> (Array2<f64>, UmapInit) {
    let model = Umap::new()
        .n_neighbors(PER_SEGMENT)
        .n_components(components)
        .n_epochs(EPOCHS)
        .learning_rate(0.0)
        .random_state(0);
    let y = model.fit_transform(x.view()).expect("fit");
    let model = model.fit(x.view()).expect("fit");
    (y, model.init_used())
}

/// By the rotational symmetry, each of the lowest `2 * highest` nontrivial modes
/// takes, at any one position within a segment, a sinusoid in the segment number
/// of frequency at most `highest`. This is checked position by position and the
/// energies summed; the phases at the six positions are not compared with each
/// other (the uneven ring below checks whole columns against a dense solution).
fn start_follows_the_segments(gap: f64, components: usize) {
    let x = segmented_ring(gap);
    // Weak, but above the pruning threshold of 1 / EPOCHS = 5e-5.
    let join = strongest_join(&x);
    assert!(
        (5e-5..=1e-3).contains(&join),
        "strongest join {join:e} does not test the regime"
    );
    let (y, used) = unpruned_start(&x, components);
    assert_eq!(used, UmapInit::Spectral);
    let highest = components / 2;
    for (c, column) in y.columns().into_iter().enumerate() {
        let centred = &column - column.mean().unwrap();
        let mut kept = 0.0;
        for position in 0..PER_SEGMENT {
            let around: ndarray::Array1<f64> = (0..SEGMENTS)
                .map(|s| centred[s * PER_SEGMENT + position])
                .collect();
            let spread = &around - around.mean().unwrap();
            kept += low_frequency_fraction(around.view(), highest) * spread.dot(&spread);
        }
        let fraction = kept / centred.dot(&centred);
        assert!(
            fraction > 0.999,
            "gap {gap}, column {c}: {fraction} of the energy follows the segments"
        );
    }
}

#[test]
fn spectral_start_of_a_ring_of_weakly_joined_segments() {
    for gap in GAPS {
        start_follows_the_segments(gap, 2);
    }
}

#[test]
fn spectral_start_with_many_clustered_eigenvalues() {
    for gap in GAPS {
        start_follows_the_segments(gap, 10);
    }
}

/// The ring with its segments pushed progressively along the circle, so that no
/// two joins are quite alike (after Codex's direct solver probe, a 120-cycle of
/// twenty segments with weak, unequal joins).
fn uneven_ring(gap: f64) -> Array2<f64> {
    let period = (PER_SEGMENT - 1) as f64 + gap;
    let radius = SEGMENTS as f64 * period / std::f64::consts::TAU;
    Array2::from_shape_fn((SEGMENTS * PER_SEGMENT, 2), |(p, axis)| {
        let segment = p / PER_SEGMENT;
        let shift = 0.001 * gap * (segment * segment) as f64 / SEGMENTS as f64;
        let arc = segment as f64 * period + (p % PER_SEGMENT) as f64 + shift;
        let angle = arc / radius;
        radius * if axis == 0 { angle.cos() } else { angle.sin() }
    })
}

/// An orthonormal basis of the constant and the `components` lowest nontrivial
/// eigenvectors of the normalized Laplacian of the pruned fuzzy graph, from the
/// crate's dense Jacobi path (`SpectralEmbedding` on a given affinity), which
/// shares no iteration with the UMAP solver.
fn dense_modes(x: &Array2<f64>, components: usize) -> Vec<ndarray::Array1<f64>> {
    let n = x.nrows();
    let neighbours = knn_search(x.view(), PER_SEGMENT, DistanceMetric::Euclidean);
    let graph = fuzzy_simplicial_set(&neighbours, PER_SEGMENT);
    let largest = graph.edges.iter().fold(0.0_f64, |m, e| m.max(e.2));
    let mut affinity = Array2::<f64>::zeros((n, n));
    for &(i, j, w) in &graph.edges {
        if w >= largest / EPOCHS as f64 {
            affinity[[i, j]] = w;
        }
    }
    let degrees = affinity.sum_axis(Axis(1));
    let scores = SpectralEmbedding::new()
        .n_components(components)
        .fit_transform_affinity(affinity.view())
        .expect("connected graph");
    // `SpectralEmbedding` divides each eigenvector by the root degrees.
    let mut vectors = vec![ndarray::Array1::<f64>::ones(n)];
    vectors.extend(
        scores
            .columns()
            .into_iter()
            .map(|c| &c * &degrees.mapv(f64::sqrt)),
    );
    let mut basis: Vec<ndarray::Array1<f64>> = Vec::new();
    for mut v in vectors {
        for _ in 0..2 {
            for b in &basis {
                let overlap = v.dot(b);
                v.scaled_add(-overlap, b);
            }
        }
        let norm = v.dot(&v).sqrt();
        basis.push(v / norm);
    }
    basis
}

/// Where the solver's restart budget used to run out and the start fell back to
/// noise. The start must be spectral, and each column (an affine image of one
/// eigenvector plus the small start noise) must lie in the dense solution's span.
#[test]
fn spectral_start_of_an_uneven_ring_matches_a_dense_solution() {
    for (gap, components) in [(22.0, 3), (22.0, 5), (26.0, 3)] {
        let x = uneven_ring(gap);
        let join = strongest_join(&x);
        assert!((5e-5..=1e-3).contains(&join), "strongest join {join:e}");
        let (y, used) = unpruned_start(&x, components);
        assert_eq!(used, UmapInit::Spectral, "gap {gap}, {components} columns");
        let basis = dense_modes(&x, components);
        for (c, column) in y.columns().into_iter().enumerate() {
            let centred = &column - column.mean().unwrap();
            let mut rest = centred.clone();
            for b in &basis {
                let overlap = rest.dot(b);
                rest.scaled_add(-overlap, b);
            }
            let outside = rest.dot(&rest) / centred.dot(&centred);
            assert!(
                outside < 1e-4,
                "gap {gap}, column {c}: {outside:e} of the energy is outside the lowest modes"
            );
        }
    }
}

// BATCH 2 PENDING: awaiting replacement by Sonnet; see the commit message and
// the PR's pending list. Do not merge while this block exists.
/*
fn used(x: &Array2<f64>, neighbours: usize, components: usize, init: UmapInit) -> UmapInit {
    let mut model = Umap::new()
        .n_neighbors(neighbours)
        .n_components(components)
        .init(init)
        .n_epochs(5)
        .random_state(0);
    assert_eq!(model.init_used(), None, "before fitting");
    model.fit(x.view()).expect("fit");
    model.init_used().expect("fitted")
}

/// `init_used` is `Random` when a spectral start was impossible: here a
/// connected graph with fewer vertices than the eigenvectors needed, where
/// umap-learn 0.6.0 likewise falls back
/// (<https://github.com/lmcinnes/umap/blob/release-0.6.0/umap/spectral.py>).
#[test]
fn init_used_reports_a_fallback_for_too_many_dimensions() {
    let x = normal(5, 3, 131);
    assert_eq!(used(&x, 4, 4, UmapInit::Spectral), UmapInit::Spectral);
    assert_eq!(used(&x, 4, 5, UmapInit::Spectral), UmapInit::Random);
}

#[test]
fn init_used_reports_the_requested_random_start() {
    assert_eq!(
        used(&normal(20, 3, 132), 5, 2, UmapInit::Random),
        UmapInit::Random
    );
}
*/
