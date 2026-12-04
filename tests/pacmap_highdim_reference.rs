//! PaCMAP on inputs around and above 100 features, against pacmap 0.9.1
//! (Apache-2.0). Above 100 features the reference centres the data and reduces it
//! to 100 dimensions with truncated SVD before anything else; see
//! `tests/fixtures/generate/pacmap_highdim.py` for the source lines, and
//! docs/tests-pacmap.md.

mod reference_support;

use ndarray::Array2;
use raso::projection::{Pacmap, PacmapInit};
use reference_support::quality::{check_measures, measure, within_margin};
use reference_support::*;
use serde_json::Value;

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

const START_TOL: f64 = 1e-9;

fn splitmix64(x: u64) -> u64 {
    let mut x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// The generator's `build`: latent integer scores and loadings plus integer noise.
fn build(recipe: &Value) -> Array2<f64> {
    let [n, d, clusters, latent] = ["n", "d", "clusters", "latent"].map(|k| count(recipe, k));
    let amplitude = real(recipe, "amplitude");
    let seed = count(recipe, "seed") as u64;
    let draw = |tag: u64, i: usize, j: usize, m: u64| {
        (splitmix64(seed + (tag << 40) + ((i as u64) << 20) + j as u64) % m) as i64
    };
    let loadings = Array2::from_shape_fn((latent, d), |(k, j)| draw(3, k, j, 7) - 3);
    let scores = Array2::from_shape_fn((n, latent), |(i, k)| {
        (draw(1, i % clusters, k, 9) - 4) * 2 + (draw(2, i, k, 3) - 1)
    });
    let signal = scores.dot(&loadings);
    Array2::from_shape_fn((n, d), |(i, j)| {
        signal[[i, j]] as f64 + amplitude * (draw(4, i, j, 2001) - 1000) as f64 / 1000.0
    })
}

fn input(fixture: &Value) -> Array2<f64> {
    let x = build(&fixture["recipe"]);
    let sum = real(fixture, "checksum");
    close("checksum", x.sum(), sum, 1e-9 * sum.abs().max(1.0));
    assert_eq!(
        x.row(0).iter().take(5).copied().collect::<Vec<_>>(),
        numbers(&fixture["first_row"])
    );
    x
}

fn neighbor_lists(x: &Array2<f64>, model: Pacmap) -> Vec<Vec<usize>> {
    let model = model.num_iters([1, 0, 0]);
    let model = model.fit(x.view()).expect("fit");
    let pairs = &model.pairs().neighbors().list();
    pairs
        .chunks(pairs.len() / x.nrows())
        .map(|c| c.iter().map(|p| p[1]).collect())
        .collect()
}

fn lists(v: &Value) -> Vec<Vec<usize>> {
    v.as_array()
        .expect("lists")
        .iter()
        .map(|row| integers(row).into_iter().map(|i| i as usize).collect())
        .collect()
}

/// Mean fraction of each point's neighbours that two pair sets share.
fn overlap(a: &[Vec<usize>], b: &[Vec<usize>]) -> f64 {
    let shared: f64 = a
        .iter()
        .zip(b)
        .map(|(p, q)| p.iter().filter(|i| q.contains(i)).count() as f64 / p.len() as f64)
        .sum();
    shared / a.len() as f64
}

/// raso's default pairs are those of the reference's preprocessing carried out
/// with an exact decomposition.
fn default_pairs_exact(fixture: &str) {
    let f = load(fixture);
    let ours = neighbor_lists(&input(&f), Pacmap::new());
    let expected = lists(&f["exact_default_neighbors"]);
    // Order within a point's list carries no weight, and the two preprocessings
    // can order near-equal neighbours differently: compare sets.
    let got = overlap(&ours, &expected);
    assert!(got == 1.0, "overlap {got}");
}

/// The reference's SVD is randomized, so its own pairs vary with the seed. raso
/// must agree with the exact reduction at least as well as the worst of them.
fn default_pairs_within_reference_spread(fixture: &str) {
    let f = load(fixture);
    let ours = neighbor_lists(&input(&f), Pacmap::new());
    let worst = numbers(&f["default_overlap_with_exact_by_seed"])
        .into_iter()
        .fold(1.0, f64::min);
    let got = overlap(&ours, &lists(&f["exact_default_neighbors"]));
    assert!(
        got >= worst,
        "overlap with exact reduction {got}, reference seeds reach {worst}"
    );
}

/// The default start is the reference's (0.01 times the first two principal
/// scores of the preprocessed data, each column up to sign), here as computed
/// with an exact decomposition. The reference casts its input to float32 first,
/// so raso is given the same rounded values. A learning rate of `f64::MIN_POSITIVE` leaves
/// the one required iteration without effect, so the embedding is the start.
fn default_start(fixture: &str) {
    let f = load(fixture);
    let y = Pacmap::new()
        .num_iters([1, 0, 0])
        .learning_rate(f64::MIN_POSITIVE)
        .fit_transform(input(&f).mapv(|v| f64::from(v as f32)).view())
        .expect("fit");
    columns_up_to_sign(
        "start",
        &y,
        &matrix(&f["exact_default_start"]),
        START_TOL,
        None,
    );
}

/// With `apply_pca(false)` on both sides, neighbours come from the raw geometry.
fn raw_pairs(fixture: &str) {
    let f = load(fixture);
    assert_eq!(
        neighbor_lists(&input(&f), Pacmap::new().apply_pca(false)),
        lists(&f["no_pca_neighbors"])
    );
}

struct Fits {
    trustworthiness: Vec<f64>,
    preservation: Vec<f64>,
}

/// The reference configurations, each with the raso settings that match it.
const CONFIGS: [(&str, bool, PacmapInit); 4] = [
    ("default", true, PacmapInit::Pca),
    ("default_random_init", true, PacmapInit::Random),
    ("no_pca", false, PacmapInit::Pca),
    ("no_pca_random_init", false, PacmapInit::Random),
];

fn fits(fixture: &Value, apply_pca: bool, init: PacmapInit) -> Fits {
    let x = input(fixture);
    let results: Vec<_> = (0..10)
        .map(|seed| {
            let y = Pacmap::new()
                .apply_pca(apply_pca)
                .init(init)
                .random_state(seed)
                .fit_transform(x.view())
                .expect("fit");
            measure(&x, &y, count(fixture, "neighbors"))
        })
        .collect();
    Fits {
        trustworthiness: results.iter().map(|m| m.trustworthiness).collect(),
        preservation: results.iter().map(|m| m.preservation).collect(),
    }
}

/// Margin rule of the other quality tests: 10 raso seeds' mean within one
/// observed range of 20 reference seeds around their mean.
fn quality(f: &Value, config: &str) {
    let &(_, apply_pca, init) = CONFIGS
        .iter()
        .find(|(name, ..)| *name == config)
        .expect("known configuration");
    let ours = fits(f, apply_pca, init);
    let reference = &f["reference"][config];
    within_margin(
        "trustworthiness",
        &ours.trustworthiness,
        &reference["trustworthiness"],
    );
    within_margin(
        "preservation",
        &ours.preservation,
        &reference["preservation"],
    );
}

macro_rules! dataset {
    ($name:ident $(, exact #[$e:meta])? $(, spread #[$s:meta])? $(, default #[$d:meta])?
     $(, default_random #[$dr:meta])? $(, raw #[$r:meta])? $(, raw_random #[$rr:meta])?) => {
        mod $name {
            use super::*;
            const F: &str = include_str!(concat!("fixtures/pacmap_highdim/", stringify!($name), ".json"));

            #[test]
            fn measures_reproduce_the_reference() {
                let mut f = load(F);
                let x = input(&f);
                f["data"] = serde_json::json!(x.rows().into_iter().map(|r| r.to_vec()).collect::<Vec<_>>());
                check_measures(&f);
            }

            #[test]
            $(#[$e])?
            fn default_neighbor_pairs_match_the_exact_reduction() {
                default_pairs_exact(F);
            }

            #[test]
            $(#[$s])?
            fn default_neighbor_pairs_are_within_the_reference_spread() {
                default_pairs_within_reference_spread(F);
            }

            #[test]
            fn default_start_matches_the_exact_pca_start() {
                default_start(F);
            }

            #[test]
            fn raw_neighbor_pairs_match_without_reduction() {
                raw_pairs(F);
            }

            #[test]
            $(#[$d])?
            fn quality_matches_the_default_reference() {
                quality(&load(F), "default");
            }

            #[test]
            $(#[$dr])?
            fn quality_matches_the_reference_with_random_start() {
                quality(&load(F), "default_random_init");
            }

            #[test]
            $(#[$r])?
            fn quality_matches_the_reference_without_reduction() {
                quality(&load(F), "no_pca");
            }

            #[test]
            $(#[$rr])?
            fn quality_matches_the_reference_without_reduction_random_start() {
                quality(&load(F), "no_pca_random_init");
            }
        }
    };
}

dataset!(below_99);
dataset!(at_100);
dataset!(above_101);
dataset!(far_above_300);
