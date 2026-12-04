//! Reference tests for HDBSCAN: golden fixtures from scikit-learn-contrib/hdbscan,
//! scikit-learn and R dbscan, plus cases ported from hdbscan and scikit-learn
//! (both BSD-3-Clause). See docs/tests-density-hierarchy.md and
//! THIRD_PARTY_NOTICES.

mod reference_support;

use ndarray::Array2;
use raso::cluster::Hdbscan;
use raso::cluster::hdbscan::HdbscanError;
use raso::cluster::hdbscan::{ClusterSelectionMethod, DistanceMetric, HdbscanModel};
use reference_support::*;
use serde_json::Value;

/// Membership probabilities and persistence are ratios of reciprocal distances.
const TOL: f64 = 1e-9;

fn fit(x: &Array2<f64>, run: &Value) -> HdbscanModel {
    Hdbscan::new()
        .min_cluster_size(count(run, "min_cluster_size"))
        .min_samples(count(run, "min_samples"))
        .cluster_selection_method(match text(run, "method") {
            "eom" => ClusterSelectionMethod::Eom,
            "leaf" => ClusterSelectionMethod::Leaf,
            other => panic!("unknown method {other}"),
        })
        .cluster_selection_epsilon(real(run, "epsilon"))
        .allow_single_cluster(run["allow_single_cluster"].as_bool().expect("flag"))
        .metric(match text(run, "metric") {
            "euclidean" => DistanceMetric::Euclidean,
            "manhattan" => DistanceMetric::Manhattan,
            other => panic!("unknown metric {other}"),
        })
        .fit(x.view())
        .expect("fit")
}

fn describe(i: usize, run: &Value) -> String {
    format!(
        "run {i} (mcs={} ms={} {} eps={} single={} {})",
        run["min_cluster_size"],
        run["min_samples"],
        text(run, "method"),
        run["epsilon"],
        run["allow_single_cluster"],
        text(run, "metric")
    )
}

fn differs(actual: &[f64], expected: &[f64]) -> bool {
    actual.len() != expected.len()
        || actual
            .iter()
            .zip(expected)
            .any(|(a, e)| (a - e).abs() > TOL)
}

/// Compare one raso fit with one reference record, returning what differs.
/// Cluster numbering is free; persistence is matched cluster by cluster.
fn compare(result: &HdbscanModel, expected: &Value) -> Vec<&'static str> {
    let labels = wide(result.labels().as_slice().unwrap().iter().copied());
    let theirs = integers(&expected["labels"]);
    let mut out = Vec::new();
    if noise(&labels) != noise(&theirs) || partition(&labels) != partition(&theirs) {
        out.push("labels");
    }
    if differs(
        result.probabilities().as_slice().unwrap(),
        &numbers(&expected["probabilities"]),
    ) {
        out.push("probabilities");
    }
    if let Some(persistence) = expected.get("persistence") {
        let persistence = numbers(persistence);
        let matched = !out.contains(&"labels")
            && persistence.len() == result.cluster_persistence().as_slice().unwrap().len()
            && labels.iter().zip(&theirs).all(|(&a, &e)| {
                a < 0
                    || (result.cluster_persistence().as_slice().unwrap()[a as usize]
                        - persistence[e as usize])
                        .abs()
                        <= TOL
            });
        if !matched {
            out.push("persistence");
        }
    }
    out
}

/// Mismatches against one reference across a dataset. Returns the number of
/// runs actually compared alongside the mismatch lines.
fn mismatches(input: &str, reference: &str) -> (usize, Vec<String>) {
    let input = load(input);
    let x = matrix(&input["data"]);
    let mut compared = 0;
    let mut out = Vec::new();
    for (i, run) in input["runs"].as_array().expect("runs").iter().enumerate() {
        let expected = &run["references"][reference];
        // Recorded where the reference itself raised.
        if expected.get("error").is_some() {
            continue;
        }
        compared += 1;
        for what in compare(&fit(&x, run), expected) {
            out.push(format!("{}: {what}", describe(i, run)));
        }
    }
    (compared, out)
}

/// Runs where raso intentionally differs from the Python references, by cause.
#[derive(Clone, Copy, PartialEq)]
enum Cause {
    /// Mutual-reachability distances tie, and raso's deterministic spanning tree
    /// orders them differently from hdbscan.
    TieOrder,
    /// A cluster promoted by `cluster_selection_epsilon`: persistence only.
    EpsilonPersistence,
}

fn known(dataset: &str, line: &str) -> Option<Cause> {
    use Cause::*;
    let run: usize = line
        .split(' ')
        .nth(1)
        .and_then(|n| n.parse().ok())
        .expect("run index");
    match (dataset, run) {
        ("moons", 0 | 4 | 5) | ("uniform", 0 | 3) | ("duplicates", 0..=2) | ("nested", 3) => {
            Some(TieOrder)
        }
        ("nested", 8 | 10) if line.ends_with("persistence") => Some(EpsilonPersistence),
        _ => None,
    }
}

fn input_of(dataset: &str) -> &'static str {
    match dataset {
        "blobs" => include_str!("fixtures/hdbscan/blobs.json"),
        "moons" => include_str!("fixtures/hdbscan/moons.json"),
        "nested" => include_str!("fixtures/hdbscan/nested.json"),
        "uniform" => include_str!("fixtures/hdbscan/uniform.json"),
        "duplicates" => include_str!("fixtures/hdbscan/duplicates.json"),
        other => panic!("unknown dataset {other}"),
    }
}

fn r_of(dataset: &str) -> &'static str {
    match dataset {
        "blobs" => include_str!("fixtures/hdbscan/blobs.r.json"),
        "moons" => include_str!("fixtures/hdbscan/moons.r.json"),
        "nested" => include_str!("fixtures/hdbscan/nested.r.json"),
        "uniform" => include_str!("fixtures/hdbscan/uniform.r.json"),
        "duplicates" => include_str!("fixtures/hdbscan/duplicates.r.json"),
        other => panic!("unknown dataset {other}"),
    }
}

const DATASETS: [&str; 5] = ["blobs", "moons", "nested", "uniform", "duplicates"];

fn unexplained(dataset: &str, reference: &str) -> (usize, Vec<String>) {
    let (n, mut lines) = mismatches(input_of(dataset), reference);
    lines.retain(|l| known(dataset, l).is_none());
    (n, lines)
}

/// R's runs, split by whether R agrees with python hdbscan on the partition.
/// R defines membership probability differently, so only labels are compared.
fn r_labels(dataset: &str, references_agree: bool) -> (usize, Vec<String>) {
    let (input, r) = (load(input_of(dataset)), load(r_of(dataset)));
    let x = matrix(&input["data"]);
    let mut compared = 0;
    let mut out = Vec::new();
    for expected in r["runs"].as_array().expect("runs") {
        let i = count(expected, "index");
        let run = &input["runs"][i];
        let theirs = integers(&expected["labels"]);
        let python = integers(&run["references"]["hdbscan"]["labels"]);
        let agree = noise(&theirs) == noise(&python) && partition(&theirs) == partition(&python);
        if agree != references_agree {
            continue;
        }
        compared += 1;
        if compare(&fit(&x, run), expected).contains(&"labels") {
            out.push(format!("{dataset} {}: labels", describe(i, run)));
        }
    }
    (compared, out)
}

fn assert_none((compared, failures): (usize, Vec<String>)) {
    assert!(compared > 0, "nothing compared");
    assert!(
        failures.is_empty(),
        "{compared} runs:\n{}",
        failures.join("\n")
    );
}

macro_rules! golden {
    ($name:ident) => {
        mod $name {
            use super::*;
            #[test]
            fn matches_hdbscan() {
                assert_none(unexplained(stringify!($name), "hdbscan"));
            }
            #[test]
            fn matches_sklearn_with_min_samples_plus_one() {
                assert_none(unexplained(stringify!($name), "sklearn_plus_one"));
            }
        }
    };
}

golden!(blobs);
golden!(moons);
golden!(nested);
golden!(uniform);
golden!(duplicates);

#[test]
fn labels_match_r_dbscan_where_references_agree() {
    let mut compared = 0;
    let mut out = Vec::new();
    for dataset in DATASETS {
        let (n, lines) = r_labels(dataset, true);
        compared += n;
        out.extend(lines.into_iter().filter(|l| {
            let tail = &l[dataset.len() + 1..];
            known(dataset, tail) != Some(Cause::TieOrder)
        }));
    }
    assert_none((compared, out));
}

/// Points whose assignment differs once each of `theirs`'s clusters is matched
/// to the cluster of `ours` it shares most points with.
fn reassigned(ours: &[i64], theirs: &[i64]) -> Vec<usize> {
    let to_ours = |label: i64| {
        if label < 0 {
            return -1;
        }
        let members: Vec<i64> = (0..theirs.len())
            .filter(|&i| theirs[i] == label && ours[i] >= 0)
            .map(|i| ours[i])
            .collect();
        members
            .iter()
            .copied()
            .max_by_key(|&c| members.iter().filter(|&&m| m == c).count())
            .unwrap_or(i64::MIN)
    };
    (0..ours.len())
        .filter(|&i| ours[i] != to_ours(theirs[i]))
        .collect()
}

fn same_partition(a: &[i64], b: &[i64]) -> bool {
    noise(a) == noise(b) && partition(a) == partition(b)
}

/// raso follows the python hdbscan package where R's `dbscan::hdbscan` differs.
/// The arbiter is `definitional`, an HDBSCAN* written from its definitions with
/// no spanning-tree order (`tests/fixtures/generate/hdbscan_definitional.py`,
/// which cites them). The parameters are equivalent: R's `minPts = m` is
/// `min_cluster_size = m`, `min_samples = m - 1`.
///
/// R disagrees with hdbscan on six runs:
/// - `blobs` 1, 2, 5 and `moons` 2, 5: ties. Every point the two assign
///   differently is equidistant at a splitting level and is noise by the
///   definition, which removes equal edges at once. Neither follows it.
/// - `duplicates` 3: a difference of algorithm, where hdbscan (and raso) equal
///   the definition. Read in R dbscan 1.3.0 `src/hdbscan.cpp`, `computeStability`
///   (<https://github.com/mhahsler/dbscan/blob/dbscan_1.3.0/src/hdbscan.cpp>;
///   GPL, read for behaviour only): a piece of two or more points but fewer than
///   `minPts` keeps its parent's identity and is recorded as leaving later,
///   instead of falling out at the split; and a leaf cluster of identical points
///   gets a `NaN` stability, so its parent is selected over it.
#[test]
fn r_differences_from_hdbscan_are_ties_or_r_rules() {
    let mut disagreeing = Vec::new();
    for dataset in DATASETS {
        let (input, r) = (load(input_of(dataset)), load(r_of(dataset)));
        let x = matrix(&input["data"]);
        for expected in r["runs"].as_array().expect("runs") {
            let i = count(expected, "index");
            let run = &input["runs"][i];
            let theirs = integers(&expected["labels"]);
            let python = integers(&run["references"]["hdbscan"]["labels"]);
            if same_partition(&theirs, &python) {
                continue;
            }
            disagreeing.push((dataset, i));
            let ours = wide(fit(&x, run).labels().as_slice().unwrap().iter().copied());
            if !TIE_RUNS.contains(&(dataset, i)) {
                assert!(
                    same_partition(&ours, &python),
                    "{dataset} {i}: raso vs hdbscan"
                );
            }
            if run["definitional"].is_null() {
                panic!("{dataset} {i}: no definitional labels");
            }
            let definition = integers(&run["definitional"]);
            if (dataset, i) == ("duplicates", 3) {
                assert!(same_partition(&python, &definition));
                assert!(same_partition(&ours, &definition));
                assert!(!same_partition(&theirs, &definition));
            } else {
                for point in reassigned(&python, &theirs) {
                    assert_eq!(definition[point], -1, "{dataset} {i}: point {point}");
                }
            }
        }
    }
    assert_eq!(
        disagreeing,
        [
            ("blobs", 1),
            ("blobs", 2),
            ("blobs", 5),
            ("moons", 2),
            ("moons", 5),
            ("duplicates", 3)
        ]
    );
}

/// (runs compared, runs where `labels` equals the definition, runs where it
/// calls a point noise that the definition clusters)
fn against_definition(labels: impl Fn(&Array2<f64>, &Value) -> Vec<i64>) -> (usize, usize, usize) {
    let (mut compared, mut equal, mut extra_noise) = (0, 0, 0);
    for dataset in DATASETS {
        let input = load(input_of(dataset));
        let x = matrix(&input["data"]);
        for run in input["runs"].as_array().expect("runs") {
            if run["definitional"].is_null() {
                continue;
            }
            let definition = integers(&run["definitional"]);
            let ours = labels(&x, run);
            compared += 1;
            equal += usize::from(same_partition(&ours, &definition));
            extra_noise += usize::from(noise(&ours).iter().any(|&i| definition[i] >= 0));
        }
    }
    (compared, equal, extra_noise)
}

/// Intended, a known departure shared with hdbscan 0.8.44
/// (<https://github.com/scikit-learn-contrib/hdbscan/blob/release-0.8.44/hdbscan/_hdbscan_linkage.pyx>):
/// both remove equal-weight edges one at a time, where the HDBSCAN* hierarchy,
/// defined as the connected components at each threshold, removes them together.
/// Points the definition leaves as noise are then often given a cluster; the
/// reverse never happens on these runs. raso keeps its own tie order.
///
/// The original Campello, Moulavi and Sander (2013) and Campello et al. (2015)
/// papers were not consulted (they could not be retrieved). Standing in for them:
/// Neto, Sander, Campello and Nascimento, <https://arxiv.org/pdf/1709.04545>,
/// section III.A, and McInnes and Healy, <https://arxiv.org/pdf/1705.07321>,
/// section 2.2, as implemented in
/// `tests/fixtures/generate/hdbscan_definitional.py`.
#[test]
fn tied_levels_are_resolved_one_edge_at_a_time_as_hdbscan_does() {
    let recorded = load(include_str!("fixtures/hdbscan/definition_agreement.json"));
    let expected = |who: &str| {
        let v = &recorded[who];
        (
            count(&recorded, "runs"),
            count(v, "equal"),
            count(v, "extra_noise"),
        )
    };
    let raso =
        against_definition(|x, run| wide(fit(x, run).labels().as_slice().unwrap().iter().copied()));
    let python = against_definition(|_, run| integers(&run["references"]["hdbscan"]["labels"]));
    assert_eq!(raso, expected("raso"), "raso");
    assert_eq!(python, expected("hdbscan"), "hdbscan");
}

// ------------------------------------------------------- intended differences

const TIE_RUNS: [(&str, usize); 9] = [
    ("moons", 0),
    ("moons", 4),
    ("moons", 5),
    ("uniform", 0),
    ("uniform", 3),
    ("duplicates", 0),
    ("duplicates", 1),
    ("duplicates", 2),
    ("nested", 3),
];

fn run_of(dataset: &str, i: usize) -> (Array2<f64>, Value) {
    let input = load(input_of(dataset));
    (matrix(&input["data"]), input["runs"][i].clone())
}

/// Intended: raso orders tied mutual-reachability distances deterministically,
/// by its own rule. hdbscan 0.8.44
/// (<https://github.com/scikit-learn-contrib/hdbscan/blob/release-0.8.44/hdbscan/_hdbscan_linkage.pyx>)
/// orders them differently, so some points change cluster or noise status; there
/// is no parameter conversion. hdbscan's values stay in the fixtures.
///
/// The expected values here are hdbscan's own linkage, condensing and extraction
/// run on a spanning tree built with raso's tie order, which
/// `tests/fixtures/generate/hdbscan_reference.py` writes out independently of
/// raso's code. So labels, probabilities and persistence of these runs differ
/// from hdbscan's for the tree alone.
#[test]
fn tie_order_runs_equal_hdbscan_on_rasos_spanning_tree() {
    let fixture = load(include_str!("fixtures/hdbscan/on_raso_tree.json"));
    let records = fixture["runs"].as_array().expect("runs");
    assert_eq!(records.len(), TIE_RUNS.len());
    for (&(dataset, i), expected) in TIE_RUNS.iter().zip(records) {
        assert_eq!(
            (text(expected, "dataset"), count(expected, "run")),
            (dataset, i)
        );
        let (x, run) = run_of(dataset, i);
        let result = fit(&x, &run);
        assert_eq!(
            compare(&result, expected),
            Vec::<&str>::new(),
            "{dataset} {}",
            describe(i, &run)
        );
        // The difference from plain hdbscan is still there to be measured.
        assert!(
            !compare(&result, &run["references"]["hdbscan"]).is_empty(),
            "{dataset} run {i} now matches hdbscan; remove it from the tie list"
        );
        let again = fit(&x, &run);
        assert_eq!(
            result.labels().as_slice().unwrap(),
            again.labels().as_slice().unwrap()
        );
        assert_eq!(
            result.probabilities().as_slice().unwrap(),
            again.probabilities().as_slice().unwrap()
        );
    }
}

/// Intended: persistence is the selected cluster's own stability. In hdbscan
/// 0.8.44 (`get_clusters` in `_hdbscan_tree.pyx`,
/// <https://github.com/scikit-learn-contrib/hdbscan/blob/release-0.8.44/hdbscan/_hdbscan_tree.pyx>)
/// EOM overwrites a non-selected node's stability with its descendants' sum and
/// persistence is read afterwards, so a cluster promoted by epsilon reports that
/// sum. The fixture's `own_persistence` recomputes the own-stability value from
/// hdbscan's condensed tree; that is the conversion.
#[test]
fn persistence_is_the_clusters_own_stability() {
    let (mut checked, mut differing) = (0, 0);
    for dataset in DATASETS {
        let input = load(input_of(dataset));
        let x = matrix(&input["data"]);
        for (i, run) in input["runs"].as_array().expect("runs").iter().enumerate() {
            if run["own_persistence"].is_null() || TIE_RUNS.contains(&(dataset, i)) {
                continue;
            }
            checked += 1;
            let result = fit(&x, run);
            let theirs = integers(&run["references"]["hdbscan"]["labels"]);
            let own = numbers(&run["own_persistence"]);
            assert_eq!(
                own.len(),
                result.cluster_persistence().as_slice().unwrap().len()
            );
            for (&ours, &other) in result.labels().as_slice().unwrap().iter().zip(&theirs) {
                if ours >= 0 {
                    close(
                        &format!("{dataset} run {i}"),
                        result.cluster_persistence().as_slice().unwrap()[ours as usize],
                        own[other as usize],
                        TOL,
                    );
                }
            }
            differing += usize::from(differs(
                &own,
                &numbers(&run["references"]["hdbscan"]["persistence"]),
            ));
        }
    }
    assert!(
        checked >= 4 && differing == 2,
        "checked {checked}, differing {differing}"
    );
}

/// Intended: `min_samples` excludes the point itself, as in hdbscan.
/// scikit-learn 1.9.1 includes it
/// (<https://github.com/scikit-learn/scikit-learn/blob/1.9.1/sklearn/cluster/_hdbscan/hdbscan.py>):
/// its value is raso's plus one.
#[test]
fn sklearn_min_samples_is_rasos_plus_one() {
    let mut changed_by_convention = 0;
    for dataset in DATASETS {
        let input = load(input_of(dataset));
        let x = matrix(&input["data"]);
        for (i, run) in input["runs"].as_array().expect("runs").iter().enumerate() {
            let same = &run["references"]["sklearn_same"];
            let plus = &run["references"]["sklearn_plus_one"];
            if TIE_RUNS.contains(&(dataset, i))
                || same["error"].is_string()
                || plus["error"].is_string()
            {
                continue;
            }
            let result = fit(&x, run);
            assert!(compare(&result, plus).is_empty(), "{dataset} run {i}");
            changed_by_convention += usize::from(!compare(&result, same).is_empty());
        }
    }
    assert!(
        changed_by_convention > 0,
        "the same value should not be equivalent"
    );
}

/// Reference fault: scikit-learn 1.9.1 raises `TypeError` from `epsilon_search`
/// (<https://github.com/scikit-learn/scikit-learn/blob/1.9.1/sklearn/cluster/_hdbscan/_tree.pyx>)
/// on three nested-cluster runs. raso completes them and agrees with hdbscan.
#[test]
fn runs_where_sklearn_raises_match_hdbscan() {
    let input = load(input_of("nested"));
    let x = matrix(&input["data"]);
    let mut raised = Vec::new();
    for (i, run) in input["runs"].as_array().expect("runs").iter().enumerate() {
        if run["references"]["sklearn_plus_one"]["error"].is_string() {
            raised.push(i);
            let mut wrong = compare(&fit(&x, run), &run["references"]["hdbscan"]);
            wrong.retain(|&w| w != "persistence");
            assert!(wrong.is_empty(), "run {i}: {wrong:?}");
        }
    }
    assert_eq!(raised, [8, 9, 10]);
}

/// Intended: the shared cosine convention defines zero vectors (0 to each other,
/// 1 to any other vector), so they form their own group.
#[test]
fn cosine_zero_vectors_cluster_together() {
    let x = Array2::from_shape_fn((12, 2), |(i, j)| if i < 6 { 0.0 } else { 1.0 + j as f64 });
    let labels = labels_of(
        Hdbscan::new()
            .min_cluster_size(3)
            .metric(DistanceMetric::Cosine),
        &x,
    );
    assert_eq!(
        partition(&labels),
        partition(&[0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    );
}

// ---------------------------------------------------------------- ported cases
// hdbscan (BSD-3-Clause):
// https://github.com/scikit-learn-contrib/hdbscan/blob/release-0.8.44/hdbscan/tests/test_hdbscan.py
// scikit-learn (BSD-3-Clause):
// https://github.com/scikit-learn/scikit-learn/blob/1.9.1/sklearn/cluster/tests/test_hdbscan.py

fn upstream_blobs() -> (Array2<f64>, Vec<i64>) {
    let v = load(include_str!("fixtures/hdbscan/upstream_blobs_input.json"));
    (matrix(&v["data"]), integers(&v["truth"]))
}

fn labels_of(model: Hdbscan, x: &Array2<f64>) -> Vec<i64> {
    wide(model.fit(x.view()).expect("fit").into_labels())
}

fn fowlkes_mallows(a: &[i64], b: &[i64]) -> f64 {
    let (mut both, mut first, mut second) = (0.0_f64, 0.0_f64, 0.0_f64);
    for i in 0..a.len() {
        for j in i + 1..a.len() {
            let (x, y) = (a[i] == a[j], b[i] == b[j]);
            both += f64::from(u8::from(x && y));
            first += f64::from(u8::from(x));
            second += f64::from(u8::from(y));
        }
    }
    both / (first * second).sqrt()
}

/// Ported from `test_hdbscan_feature_array` (scikit-learn) with its
/// `check_label_quality`, using hdbscan's default `min_samples` convention.
#[test]
fn sklearn_feature_array_quality() {
    let (x, truth) = upstream_blobs();
    let labels = labels_of(Hdbscan::new(), &x);
    assert_eq!(partition(&labels).len(), 3);
    assert!(fowlkes_mallows(&labels, &truth) > 0.99);
}

/// Ported from `test_hdbscan_no_clusters` (hdbscan).
#[test]
fn hdbscan_no_clusters_when_min_cluster_size_exceeds_n() {
    let (x, _) = upstream_blobs();
    let labels = labels_of(Hdbscan::new().min_cluster_size(x.nrows() + 1), &x);
    assert!(partition(&labels).is_empty());
}

/// Ported from `test_hdbscan_min_cluster_size` (hdbscan).
#[test]
fn hdbscan_clusters_are_at_least_min_cluster_size() {
    let (x, _) = upstream_blobs();
    for size in 2..=x.nrows() {
        let labels = labels_of(Hdbscan::new().min_cluster_size(size), &x);
        for group in partition(&labels) {
            assert!(group.len() >= size, "min_cluster_size={size}");
        }
    }
}

/// Ported from `test_hdbscan_better_than_dbscan` (scikit-learn).
#[test]
fn sklearn_finds_four_clusters_of_differing_density() {
    let x = matrix(
        &load(include_str!(
            "fixtures/hdbscan/sklearn_difficult_input.json"
        ))["data"],
    );
    assert_eq!(partition(&labels_of(Hdbscan::new(), &x)).len(), 4);
}

/// Ported from `test_hdbscan_badargs` (hdbscan): the cases raso's typed builder
/// can express.
#[test]
fn hdbscan_bad_arguments_are_rejected() {
    let (x, _) = upstream_blobs();
    for model in [
        Hdbscan::new().min_cluster_size(1),
        Hdbscan::new().min_samples(0),
        Hdbscan::new().cluster_selection_epsilon(-1.0),
    ] {
        assert!(model.fit(x.view()).is_err());
    }
}

/// Ported from `test_hdbscan_too_many_min_samples` (scikit-learn 1.9.1
/// `sklearn/cluster/tests/test_hdbscan.py`), which raises. raso's `min_samples`
/// excludes the point itself, so its largest value is `n - 1`.
#[test]
fn sklearn_too_many_min_samples_is_rejected() {
    let (x, _) = upstream_blobs();
    let n = x.nrows();
    assert!(Hdbscan::new().min_samples(n - 1).fit(x.view()).is_ok());
    for m in [n, n + 1] {
        assert!(Hdbscan::new().min_samples(m).fit(x.view()).is_err(), "{m}");
    }
}

fn too_large(x: &Array2<f64>, min_samples: usize) {
    let outcome = Hdbscan::new()
        .min_samples(min_samples)
        .fit(x.view())
        .map(|_| ());
    assert_eq!(
        outcome,
        Err(HdbscanError::MinSamplesTooLarge {
            min_samples,
            n_samples: x.nrows(),
        })
    );
}

/// Intended: an explicit `min_samples` above `n - 1` is an error, as in
/// scikit-learn 1.9.1. hdbscan 0.8.44 instead clamps it (`min(size - 1,
/// min_samples)` in `hdbscan_.py`); its result stays in the fixture, and passing
/// `n - 1` reproduces it (below).
#[test]
fn oversized_min_samples_is_rejected_unlike_hdbscan() {
    let (x, _) = upstream_blobs();
    too_large(&x, x.nrows());
    too_large(&x, x.nrows() + 1);
}

/// With one row no explicit `min_samples` fits; left unset, the row is noise.
#[test]
fn one_row_takes_no_explicit_min_samples() {
    let x = ndarray::array![[1.0, 2.0]];
    too_large(&x, 1);
    assert_eq!(labels_of(Hdbscan::new(), &x), [-1]);
}

#[test]
fn the_largest_min_samples_reproduces_hdbscans_clamped_result() {
    let input = load(include_str!("fixtures/hdbscan/upstream_blobs_input.json"));
    let x = matrix(&input["data"]);
    let result = Hdbscan::new()
        .min_samples(x.nrows() - 1)
        .fit(x.view())
        .expect("fit");
    let wrong = compare(&result, &input["hdbscan_oversized_min_samples"]);
    assert!(wrong.is_empty(), "{wrong:?}");
}

/// A `min_samples` left to default from `min_cluster_size` is not an error when
/// it exceeds `n - 1`.
#[test]
fn a_defaulted_min_samples_above_the_data_is_accepted() {
    let (x, _) = upstream_blobs();
    assert!(
        Hdbscan::new()
            .min_cluster_size(x.nrows())
            .fit(x.view())
            .is_ok()
    );
}

/// From `test_missing_data` (hdbscan 0.8.44), where non-finite rows become noise
/// and the rest are clustered. raso intentionally rejects them. Conversion: drop
/// those rows, fit, and label them -1.
#[test]
fn non_finite_rows_are_rejected_and_dropping_them_matches_hdbscan() {
    let input = load(include_str!("fixtures/hdbscan/upstream_blobs_input.json"));
    let x = matrix(&input["data"]);
    let mut missing = x.clone();
    missing.row_mut(0).assign(&ndarray::array![f64::NAN, 1.0]);
    missing
        .row_mut(5)
        .assign(&ndarray::array![f64::NAN, f64::NAN]);
    let outcome = Hdbscan::new().fit(missing.view()).map(|_| ());
    assert_eq!(outcome, Err(HdbscanError::NonFiniteInput));
    let kept: Vec<usize> = (0..x.nrows()).filter(|&i| i != 0 && i != 5).collect();
    let ours = labels_of(Hdbscan::new(), &x.select(ndarray::Axis(0), &kept));
    let mut restored = vec![-1; x.nrows()];
    for (&row, label) in kept.iter().zip(ours) {
        restored[row] = label;
    }
    let theirs = integers(&input["hdbscan_missing_rows"]["labels"]);
    assert_eq!(noise(&restored), noise(&theirs));
    assert_eq!(partition(&restored), partition(&theirs));
}

/// Ported from `test_hdbscan_allow_single_cluster_with_epsilon` (hdbscan), on
/// upstream's `np.random.seed(0)` input.
#[test]
fn hdbscan_allow_single_cluster_with_epsilon() {
    let x = matrix(&load(include_str!("fixtures/hdbscan/uniform_square_input.json"))["data"]);
    for (epsilon, expected_noise) in [(0.0, 46), (0.2, 2)] {
        let model = Hdbscan::new()
            .min_cluster_size(5)
            .cluster_selection_epsilon(epsilon)
            .allow_single_cluster(true);
        let labels = labels_of(model, &x);
        assert_eq!(noise(&labels).len(), expected_noise, "epsilon={epsilon}");
    }
}

// ------------------------------------------------- selection on a boundary
// Small line data from `fixtures/hdbscan/selection.json`, with hdbscan 0.8.44's
// results (`get_clusters` in `_hdbscan_tree.pyx`,
// <https://github.com/scikit-learn-contrib/hdbscan/blob/release-0.8.44/hdbscan/_hdbscan_tree.pyx>).

/// (raso's fit, hdbscan's record) for one named case.
fn selection(name: &str) -> (HdbscanModel, Value) {
    let fixture = load(include_str!("fixtures/hdbscan/selection.json"));
    let case = fixture["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .find(|c| text(c, "name") == name)
        .unwrap_or_else(|| panic!("no case {name}"));
    (fit(&matrix(&case["data"]), case), case["hdbscan"].clone())
}

fn matches_hdbscan_on(names: &[&str]) {
    let wrong: Vec<String> = names
        .iter()
        .filter_map(|name| {
            let (ours, theirs) = selection(name);
            let wrong = compare(&ours, &theirs);
            (!wrong.is_empty()).then(|| {
                format!(
                    "{name}: {wrong:?}, raso {:?}",
                    ours.labels().as_slice().unwrap()
                )
            })
        })
        .collect();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// On an exact stability tie EOM keeps the parent, as the definition and hdbscan
/// do. Every distance here is a power of two, so the stabilities are exact. The
/// tied parent is the root in some cases and an inner cluster in others.
#[test]
fn exact_stability_ties_keep_the_parent() {
    matches_hdbscan_on(&[
        "tie_root",
        "tie_root_mcs3",
        "tie_inner_mcs3",
        "tie_inner_mcs3_without_single",
    ]);
}

/// Intended: raso's order of tied mutual-reachability edges. Points
/// 0,1,3,5,9,10 on a line: inside the cluster {0,1,3,5} two edges of weight 2
/// tie. hdbscan 0.8.44 orders them so that the cluster splits into {0,1} and
/// {3,5}, whose stabilities then tie with it (probabilities all 1, persistence
/// .25 and .75); with raso's order points 3 and 5 simply leave it
/// (probabilities 1,1,.5,.5,1,1, persistence .5 and .75). The difference is the
/// order of the tied edges, not the rule for a stability tie. Expected values are
/// hdbscan's own condensing and extraction on a spanning tree with raso's order;
/// its end-to-end result stays beside them in the fixture.
#[test]
fn tied_edges_inside_a_cluster_follow_rasos_order() {
    let fixture = load(include_str!("fixtures/hdbscan/selection.json"));
    for name in ["tie_inner", "tie_inner_without_single"] {
        let case = fixture["cases"]
            .as_array()
            .expect("cases")
            .iter()
            .find(|c| text(c, "name") == name)
            .expect("case");
        let ours = fit(&matrix(&case["data"]), case);
        let wrong = compare(&ours, &case["hdbscan_on_raso_tree"]);
        assert!(wrong.is_empty(), "{name}: {wrong:?}");
        assert_eq!(
            ours.labels().as_slice().unwrap(),
            [0, 0, 0, 0, 1, 1],
            "{name}"
        );
        values_close(
            name,
            ours.probabilities().as_slice().unwrap(),
            &[1.0, 1.0, 0.5, 0.5, 1.0, 1.0],
            TOL,
            1.0,
        );
        values_close(
            name,
            ours.cluster_persistence().as_slice().unwrap(),
            &[0.5, 0.75],
            TOL,
            1.0,
        );
        // hdbscan's own tree order gives another answer.
        let theirs = &case["hdbscan"];
        values_close(
            name,
            &numbers(&theirs["probabilities"]),
            &[1.0; 6],
            TOL,
            1.0,
        );
        values_close(
            name,
            &numbers(&theirs["persistence"]),
            &[0.25, 0.75],
            TOL,
            1.0,
        );
    }
}

#[test]
fn selection_cases_on_which_both_agree() {
    matches_hdbscan_on(&["epsilon_past_a_birth"]);
}

/// raso's result, and that it still differs from hdbscan's recorded one.
fn keeps(name: &str, labels: &[i32], probabilities: &[f64], persistence: &[f64]) -> Value {
    let (ours, theirs) = selection(name);
    assert_eq!(ours.labels().as_slice().unwrap(), labels, "{name}");
    values_close(
        name,
        ours.probabilities().as_slice().unwrap(),
        probabilities,
        TOL,
        1.0,
    );
    values_close(
        name,
        ours.cluster_persistence().as_slice().unwrap(),
        persistence,
        TOL,
        1.0,
    );
    assert!(!compare(&ours, &theirs).is_empty(), "{name} now matches");
    theirs
}

/// Intended: raso sums stabilities in `f64`. Here the children exceed the root
/// by about 3e-9 and are kept; hdbscan, which loses that difference in single
/// precision, keeps one cluster.
#[test]
fn a_near_tie_is_resolved_in_double_precision() {
    let theirs = keeps(
        "near_tie",
        &[0, 0, 0, 1, 1, 1],
        &[1.0; 6],
        &[0.499_999_999_5, 0.500_000_000_5],
    );
    assert_eq!(integers(&theirs["labels"]), [0; 6]);
}

/// Intended: leaf selection with `allow_single_cluster` and no child clusters
/// selects the root as EOM does (hdbscan's own EOM gives these labels on this
/// tree); hdbscan's leaf selection returns all noise.
#[test]
fn leaf_selection_without_children_keeps_the_root() {
    let theirs = keeps(
        "leaf_without_children",
        &[0, 0, 0, -1, -1],
        &[1.0, 1.0, 1.0, 0.0, 0.0],
        &[1.0],
    );
    assert_eq!(integers(&theirs["labels"]), [-1; 5]);
    let (_, eom) = selection("eom_on_the_same_tree");
    assert_eq!(integers(&eom["labels"]), [0, 0, 0, -1, -1]);
}

/// Intended: with fewer points than `min_cluster_size` nothing is a cluster,
/// even with `allow_single_cluster`; hdbscan returns one cluster of all points.
#[test]
fn fewer_points_than_a_cluster_are_all_noise() {
    let theirs = keeps("fewer_points_than_a_cluster", &[-1; 5], &[0.0; 5], &[]);
    assert_eq!(integers(&theirs["labels"]), [0; 5]);
}

/// Intended: at `cluster_selection_epsilon` exactly equal to a birth distance
/// raso keeps the cluster born there; hdbscan treats those points as noise. Just
/// past the boundary the two agree (`selection_cases_on_which_both_agree`).
#[test]
fn an_epsilon_equal_to_a_birth_distance_keeps_that_cluster() {
    let theirs = keeps(
        "epsilon_at_a_birth",
        &[0, 0, 0, 0, 1, 1],
        &[1.0; 6],
        &[1.0 / 3.0, 5.0 / 6.0],
    );
    assert_eq!(integers(&theirs["labels"]), [-1, -1, -1, -1, 1, 1]);
    assert_eq!(
        selection("epsilon_past_a_birth")
            .0
            .labels()
            .as_slice()
            .unwrap(),
        [0; 6]
    );
}

/// Intended: persistence is clamped to [0, 1]; hdbscan reports 4/3 here.
#[test]
fn persistence_is_at_most_one() {
    let theirs = keeps(
        "eom_on_the_same_tree",
        &[0, 0, 0, -1, -1],
        &[1.0, 1.0, 1.0, 0.0, 0.0],
        &[1.0],
    );
    values_close(
        "hdbscan",
        &numbers(&theirs["persistence"]),
        &[4.0 / 3.0],
        TOL,
        1.0,
    );
}

/// Intended: a cluster with no labelled members has persistence 0; hdbscan
/// reports 1.
#[test]
fn an_empty_cluster_has_no_persistence() {
    // `compare` matches persistence through labelled points, and there are none.
    let (ours, theirs) = selection("epsilon_leaves_a_cluster_empty");
    assert_eq!(ours.labels().as_slice().unwrap(), [-1; 5]);
    assert_eq!(integers(&theirs["labels"]), [-1; 5]);
    assert_eq!(ours.cluster_persistence().as_slice().unwrap(), [0.0]);
    assert_eq!(numbers(&theirs["persistence"]), [1.0]);
}
