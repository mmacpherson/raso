//! Reference tests for PaCMAP: the reference package's weight schedule, pair
//! losses, gradients, neighbour pairs and embedding quality, plus cases ported
//! from its tests (Apache-2.0). See docs/tests-pacmap.md and
//! THIRD_PARTY_NOTICES.

mod reference_support;

use ndarray::Array2;
use raso::__internal::{PairKind, pair_objective_gradient, phase_weights};
use raso::projection::pacmap::PairSet;
use raso::projection::{Pacmap, PacmapInit};
use reference_support::quality::{check_measures, measure, within_margin};
use reference_support::*;
use serde_json::Value;
use std::collections::BTreeSet;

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

const OBJECTIVE: &str = include_str!("fixtures/pacmap/objective.json");

#[test]
fn phase_weights_match_the_reference_schedule() {
    for schedule in load(OBJECTIVE)["schedules"].as_array().expect("schedules") {
        let iters = integers(&schedule["num_iters"]);
        let iters = [iters[0] as usize, iters[1] as usize, iters[2] as usize];
        for (i, expected) in schedule["weights"]
            .as_array()
            .expect("weights")
            .iter()
            .enumerate()
        {
            let expected = numbers(expected);
            for (a, e) in phase_weights(i, iters).into_iter().zip(expected) {
                close(&format!("{iters:?} iteration {i}"), a, e, 1e-12 * e.abs());
            }
        }
    }
}

/// The reference evaluates in float32, hence 1e-6 relative.
#[test]
fn pair_losses_and_gradients_match_the_reference() {
    for case in load(OBJECTIVE)["pairs"].as_array().expect("pairs") {
        let kind = match text(case, "kind") {
            "neighbor" => PairKind::Neighbor,
            "mid_near" => PairKind::MidNear,
            "further" => PairKind::Further,
            other => panic!("unknown kind {other}"),
        };
        let (squared, weight) = (real(case, "squared_distance"), real(case, "weight"));
        let (loss, multiplier) = pair_objective_gradient(squared, kind, weight);
        let label = format!("{kind:?} w={weight} d2={squared}");
        let expected = real(case, "loss");
        close(
            &format!("{label} loss"),
            loss,
            expected,
            1e-6 * expected.abs(),
        );
        if let Some(expected) = case["multiplier"].as_f64() {
            close(
                &format!("{label} gradient"),
                multiplier,
                expected,
                1e-6 * expected.abs(),
            );
        }
    }
}

fn pairs_of(x: &Array2<f64>, k: usize) -> PairSet {
    // Pair selection happens before optimisation, so one iteration suffices.
    let model = Pacmap::new().n_neighbors(k).num_iters([1, 0, 0]);
    let model = model.fit(x.view()).expect("fit");
    model.pairs().clone()
}

fn rows(v: &Value) -> Vec<[usize; 2]> {
    v.as_array()
        .expect("pairs")
        .iter()
        .map(|p| {
            let p = integers(p);
            [p[0] as usize, p[1] as usize]
        })
        .collect()
}

/// Neighbour pairs, in order, against the reference's selection from exact
/// neighbours and from its default fit; `k` is the reference's effective count.
fn neighbors(fixture: &str) {
    let fixture = load(fixture);
    let k = integers(&fixture["counts"])[0] as usize;
    let ours = pairs_of(&matrix(&fixture["data"]), k).neighbors().list();
    assert_eq!(ours, rows(&fixture["exact_neighbors"]), "exact neighbours");
    assert_eq!(ours, rows(&fixture["default_fit_neighbors"]), "default fit");
}

/// Pair counts when both sides are asked for the same `n_neighbors`.
fn counts(fixture: &str) {
    let fixture = load(fixture);
    let x = matrix(&fixture["data"]);
    let pairs = pairs_of(&x, count(&fixture, "n_neighbors"));
    let per_point = |p: &[[usize; 2]]| (p.len() / x.nrows()) as i64;
    assert_eq!(
        vec![
            per_point(&pairs.neighbors().list()),
            per_point(&pairs.mid_near().list()),
            per_point(&pairs.further().list())
        ],
        integers(&fixture["counts"])
    );
}

macro_rules! pair_fixture {
    ($name:ident $(, #[$counts:meta])?) => {
        mod $name {
            use super::*;
            const F: &str = include_str!(concat!("fixtures/pacmap/pairs_", stringify!($name), ".json"));
            #[test]
            fn neighbor_pairs_match_the_reference() {
                neighbors(F);
            }
            #[test]
            $(#[$counts])?
            fn pair_counts_match_the_reference() {
                counts(F);
            }
        }
    };
}

pair_fixture!(gaussian);
pair_fixture!(varying_density);
pair_fixture!(blobs);
pair_fixture!(tiny);

/// Properties the reference's samplers guarantee, whatever the random stream.
#[test]
fn sampled_pairs_respect_the_reference_exclusions() {
    let x = normal(80, 4, 111);
    let pairs = pairs_of(&x, 10);
    for i in 0..80 {
        let of = |p: &[[usize; 2]]| -> Vec<usize> {
            p.iter().filter(|v| v[0] == i).map(|v| v[1]).collect()
        };
        let (near, mid, far) = (
            of(&pairs.neighbors().list()),
            of(&pairs.mid_near().list()),
            of(&pairs.further().list()),
        );
        for list in [&near, &mid, &far] {
            assert!(!list.contains(&i));
            assert_eq!(list.iter().collect::<BTreeSet<_>>().len(), list.len());
        }
        assert!(far.iter().all(|j| !near.contains(j)));
    }
}

// --------------------------------------------------------- embedding quality

struct Fits {
    trustworthiness: Vec<f64>,
    preservation: Vec<f64>,
}

fn fits(fixture: &Value, init: PacmapInit) -> Fits {
    let x = matrix(&fixture["data"]);
    let results: Vec<_> = (0..10)
        .map(|seed| {
            let y = Pacmap::new()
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

/// `reference_pca_init` is the package default, as raso's PCA start is;
/// `reference_random_init` matches [`PacmapInit::Random`].
fn spread(f: &Value, reference: &str) {
    let init = match reference {
        "reference_pca_init" => PacmapInit::Pca,
        "reference_random_init" => PacmapInit::Random,
        other => panic!("unknown reference {other}"),
    };
    let ours = fits(f, init);
    within_margin(
        "trustworthiness",
        &ours.trustworthiness,
        &f[reference]["trustworthiness"],
    );
    within_margin(
        "preservation",
        &ours.preservation,
        &f[reference]["preservation"],
    );
}

macro_rules! quality {
    ($name:ident $(, default #[$d:meta])? $(, random #[$r:meta])?) => {
        mod $name {
            use super::*;
            const F: &str = include_str!(concat!("fixtures/quality/", stringify!($name), ".json"));

            #[test]
            fn measures_reproduce_the_reference() {
                check_measures(&load(F));
            }

            #[test]
            $(#[$d])?
            fn quality_matches_the_default_reference() {
                spread(&load(F), "reference_pca_init");
            }

            #[test]
            $(#[$r])?
            fn quality_matches_the_random_start_reference() {
                spread(&load(F), "reference_random_init");
            }
        }
    };
}

quality!(pacmap_blobs);
quality!(pacmap_s_curve);
quality!(pacmap_nested);

// ---------------------------------------------------------------- ported cases
// https://github.com/YingfanWang/PaCMAP/blob/v0.9.1/test/test_general.py and
// test/test_utils.py (Apache-2.0). Backend, plotting, download, persistence and
// transform cases have no raso counterpart. Sizes follow upstream.

/// `test_pacmap_deterministic_random_state`.
#[test]
fn pacmap_same_seed_gives_same_embedding() {
    let x = normal(1000, 20, 112);
    let run = || {
        Pacmap::new()
            .random_state(10)
            .fit_transform(x.view())
            .unwrap()
    };
    assert_eq!(run(), run());
}

/// From `test_pacmap_nondeterministic_default`
/// (<https://github.com/YingfanWang/PaCMAP/blob/v0.9.1/test/test_general.py>):
/// without `random_state` the reference gives different embeddings each time.
/// raso is intentionally deterministic by default; vary `random_state` to get
/// the reference's behaviour.
#[test]
fn pacmap_is_deterministic_without_a_seed() {
    let x = normal(200, 20, 113);
    let run = |model: Pacmap| model.fit_transform(x.view()).unwrap();
    assert_eq!(run(Pacmap::new()), run(Pacmap::new()));
    assert_ne!(run(Pacmap::new()), run(Pacmap::new().random_state(1)));
}

/// `test_pacmap_small_dataset`: more dimensions than samples.
#[test]
fn pacmap_small_wide_dataset() {
    let y = Pacmap::new()
        .random_state(20)
        .fit_transform(normal(40, 60, 114).view())
        .unwrap();
    assert_eq!(y.dim(), (40, 2));
}

/// `test_pacmap_same_dimensional_2d` and `_3d`.
#[test]
fn pacmap_same_input_and_output_dimension() {
    for d in [2, 3] {
        let y = Pacmap::new()
            .n_components(d)
            .fit_transform(normal(1000, d, 115).view())
            .unwrap();
        assert_eq!(y.dim(), (1000, d));
        assert!(y.iter().all(|v| v.is_finite()));
    }
}
