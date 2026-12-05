//! Progress reporting and early stop, through the public API only.
//!
//! The exact segment sequences below are change detectors: which phases an
//! estimator reports is not part of the semver promise. The segment contract,
//! the stop rule and the values are.

use ndarray::{Array2, array};
use raso::cluster::hdbscan::HdbscanError;
use raso::cluster::*;
use raso::projection::manifold::ManifoldError;
use raso::projection::mds::MdsError;
use raso::projection::pacmap::PacmapError;
use raso::projection::pca::{KernelPcaError, PcaError, PpcaError, SvdError};
use raso::projection::tsne::TsneError;
use raso::projection::umap::UmapError;
use raso::projection::*;
use raso::{Phase, Progress, Total};
use std::ops::ControlFlow;

type Log = Vec<Progress>;

/// Run `$params.$fit_with($x)` and return `(result, events)`.
macro_rules! record {
    ($params:expr, $fit_with:ident, $x:expr) => {{
        let mut log: Log = Vec::new();
        let result = $params.$fit_with($x.view(), |p: &Progress| {
            log.push(*p);
            ControlFlow::Continue(())
        });
        (result, log)
    }};
}

/// Break at the first event for which `when` holds.
fn stop_when(when: impl Fn(&Progress) -> bool) -> impl FnMut(&Progress) -> ControlFlow<()> {
    move |p| {
        if when(p) {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    }
}

/// A segment as expected: phase, total, completed units, restart.
type Segment = (Phase, Total, usize, Option<(usize, usize)>);

fn plain(phase: Phase, total: Total, units: usize) -> Segment {
    (phase, total, units, None)
}

fn exact(phase: Phase, n: usize) -> Segment {
    plain(phase, Total::Exact(n), n)
}

/// The whole event sequence is exactly these segments, each an entry at step
/// 0 followed by steps 1, 2, ..., numbered from 0.
fn assert_sequence(name: &str, log: &[Progress], expected: &[Segment]) {
    let wanted: Vec<_> = expected
        .iter()
        .enumerate()
        .flat_map(|(segment, &(phase, total, units, restart))| {
            (0..=units).map(move |step| (segment as u64, phase, step, total, restart))
        })
        .collect();
    let got: Vec<_> = log
        .iter()
        .map(|p| {
            let restart = p.restart.map(|r| (r.index, r.of));
            (p.segment, p.phase, p.step, p.total, restart)
        })
        .collect();
    assert_eq!(got, wanted, "{name}");
}

/// Two points: every symmetric eigenproblem they pose is at most 2 x 2, which
/// one Jacobi sweep of two pivot rows solves.
fn two() -> Array2<f64> {
    array![[0.0, 0.0], [3.0, 1.0]]
}

/// Two well-separated triangles.
fn six() -> Array2<f64> {
    array![
        [0.0, 0.0],
        [1.0, 0.2],
        [0.2, 1.1],
        [8.0, 8.0],
        [9.0, 8.3],
        [8.1, 9.2]
    ]
}

/// Three overlapping groups on a deterministic lattice.
fn overlapping(n: usize, d: usize) -> Array2<f64> {
    Array2::from_shape_fn((n, d), |(i, j)| {
        let h = (i * 31 + j * 17 + i * i * 7 + i * j * 13) % 101;
        (i % 3) as f64 * 1.2 + h as f64 / 40.0
    })
}

// ---------------------------------------------------------------- sequences

#[test]
fn eigensolver_estimators_report_one_segment_per_sweep() {
    let sweep = exact(Phase::Eigensolver, 2);
    let rows = exact(Phase::Neighbors, 1);
    let x = array![[0.0, 0.0], [1.0, 0.5], [5.0, 5.0], [6.0, 5.2]];

    let (r, log) = record!(Pca::new(), fit_with, x);
    r.expect("pca");
    assert_sequence("pca", &log, &[sweep]);
    let (r, log) = record!(TruncatedSvd::new().n_components(1), fit_with, x);
    r.expect("svd");
    assert_sequence("svd", &log, &[sweep]);
    let (r, log) = record!(Ppca::new().n_components(1), fit_with, x);
    r.expect("ppca");
    assert_sequence("ppca closed form", &log, &[sweep]);
    let (r, log) = record!(KernelPca::new().n_components(1), fit_with, two());
    r.expect("kernel pca");
    assert_sequence("kernel pca", &log, &[rows, sweep]);
    let (r, log) = record!(Mds::new().n_components(1), fit_with, two());
    r.expect("mds");
    assert_sequence("mds", &log, &[rows, sweep]);
    let distances = array![[0.0, 2.0], [2.0, 0.0]];
    let (r, log) = record!(Mds::new().n_components(1), fit_distances_with, distances);
    r.expect("mds distances");
    assert_sequence("mds from distances", &log, &[sweep]);
    let (r, log) = record!(
        Isomap::new().n_components(1).n_neighbors(1),
        fit_with,
        two()
    );
    r.expect("isomap");
    assert_sequence(
        "isomap",
        &log,
        &[rows, exact(Phase::ShortestPaths, 2), sweep],
    );
    let spectral = SpectralEmbedding::new().n_components(1).n_neighbors(1);
    let (r, log) = record!(spectral, fit_with, two());
    r.expect("spectral");
    assert_sequence("spectral", &log, &[rows, sweep]);
    let affinity = array![[0.0, 1.0], [1.0, 0.0]];
    let (r, log) = record!(spectral, fit_affinity_with, affinity);
    r.expect("spectral affinity");
    assert_sequence("spectral from affinity", &log, &[sweep]);
}

#[test]
fn clusterers_report_their_phases_with_their_units() {
    let (r, log) = record!(Dbscan::new().eps(2.0).min_samples(2), fit_with, six());
    r.expect("dbscan");
    assert_sequence(
        "dbscan",
        &log,
        &[exact(Phase::Neighbors, 1), exact(Phase::Expansion, 6)],
    );
    let (r, log) = record!(Agglomerative::new().n_clusters(2), fit_with, six());
    r.expect("ward");
    assert_sequence(
        "ward",
        &log,
        &[exact(Phase::Neighbors, 1), exact(Phase::Tree, 5)],
    );
    let single = Agglomerative::new().n_clusters(2).linkage(Linkage::Single);
    let (r, log) = record!(single, fit_with, six());
    r.expect("single");
    assert_sequence("single linkage", &log, &[exact(Phase::Tree, 5)]);
    let hdbscan = Hdbscan::new().min_cluster_size(2).min_samples(2);
    let (r, log) = record!(hdbscan, fit_with, six());
    r.expect("hdbscan");
    assert_sequence(
        "hdbscan",
        &log,
        &[
            exact(Phase::Neighbors, 1),
            plain(Phase::Tree, Total::Unknown, 0),
        ],
    );
}

#[test]
fn kmeans_reports_each_run_with_its_label() {
    let (r, log) = record!(KMeans::new().n_clusters(2).n_init(2), fit_with, six());
    r.expect("k-means");
    let run = |i| {
        [
            (Phase::Initialization, Total::Exact(1), 1, Some((i, 2))),
            // Seeded one centre in each triangle: one update moves the
            // centres to the means and the next finds them still.
            (Phase::Optimization, Total::AtMost(300), 2, Some((i, 2))),
        ]
    };
    assert_sequence("k-means", &log, &[run(0), run(1)].concat());
    assert!(log.iter().all(|p| p.objective.is_none()));
}

#[test]
fn gmm_reports_each_run_and_its_nested_kmeans_as_initialisation() {
    let gmm = GaussianMixture::new().n_components(2).n_init(2).max_iter(3);
    let (r, log) = record!(gmm, fit_with, six());
    r.expect("gmm");
    let run = |i| {
        [
            (Phase::Initialization, Total::Exact(1), 1, Some((i, 2))),
            (Phase::Initialization, Total::AtMost(300), 2, Some((i, 2))),
            (Phase::Optimization, Total::AtMost(3), 2, Some((i, 2))),
        ]
    };
    assert_sequence("gmm", &log, &[run(0), run(1)].concat());
}

#[test]
fn gmm_objective_is_the_bound_of_the_parameters_entering_the_iteration() {
    let x = overlapping(45, 2);
    let gmm = GaussianMixture::new().n_components(3).tol(0.0).max_iter(6);
    let (r, log) = record!(gmm, fit_with, x);
    assert_eq!(r.expect("gmm").n_iter(), 6);
    for p in &log {
        assert_eq!(
            p.objective.is_some(),
            p.phase == Phase::Optimization && p.step > 0,
            "{p:?}"
        );
    }
    let objectives: Vec<f64> = log.iter().filter_map(|p| p.objective).collect();
    assert_eq!(objectives.len(), 6);
    // Iteration k reports the bound of the model after k - 1 iterations.
    for k in 2..=6 {
        let shorter = gmm.clone().max_iter(k - 1).fit(x.view()).expect("fit");
        assert_eq!(
            objectives[k - 1].to_bits(),
            shorter.lower_bound().to_bits(),
            "iteration {k}"
        );
    }
}

#[test]
fn ppca_em_objective_is_the_public_log_likelihood() {
    // A scale far from 1, so the change of units is large.
    let x = overlapping(30, 4) * 250.0;
    let ppca = Ppca::new()
        .n_components(2)
        .solver(PpcaSolver::Em)
        .tol(1e-300)
        .max_iter(5);
    let (r, log) = record!(ppca, fit_with, x);
    let model = r.expect("ppca");
    assert_sequence(
        "ppca em",
        &log,
        &[plain(Phase::Optimization, Total::AtMost(5), 5)],
    );
    let history = model.log_likelihood_history();
    assert_eq!(history.len(), 6);
    assert_eq!(log[0].objective, None);
    for p in &log[1..] {
        assert_eq!(
            p.objective.expect("objective").to_bits(),
            history[p.step].to_bits(),
            "update {}",
            p.step
        );
    }
}

#[test]
fn neighbour_embeddings_report_their_phases() {
    let tsne = Tsne::new().perplexity(1.5).n_iter(3);
    let (r, log) = record!(tsne, fit_with, six());
    r.expect("tsne");
    assert_sequence(
        "tsne",
        &log,
        &[
            exact(Phase::Neighbors, 1),
            exact(Phase::Affinities, 1),
            exact(Phase::Optimization, 3),
        ],
    );
    let umap = Umap::new()
        .n_neighbors(2)
        .n_epochs(3)
        .init(UmapInit::Random);
    let (r, log) = record!(umap, fit_with, six());
    r.expect("umap");
    assert_sequence(
        "umap, random start",
        &log,
        &[exact(Phase::Neighbors, 1), exact(Phase::Optimization, 3)],
    );
    // Two components of three points, one coordinate: a 3 x 3 eigensolve per
    // component, a segment per sweep.
    let umap = Umap::new().n_neighbors(2).n_components(1).n_epochs(2);
    let (r, log) = record!(umap, fit_with, six());
    r.expect("umap");
    let sweeps = (log.len() - 2 - 3) / 4;
    assert!(sweeps >= 2, "{log:?}");
    let mut expected = vec![exact(Phase::Neighbors, 1)];
    expected.extend(vec![exact(Phase::Eigensolver, 3); sweeps]);
    expected.push(exact(Phase::Optimization, 2));
    assert_sequence("umap, spectral start", &log, &expected);
    let pacmap = Pacmap::new().n_neighbors(2).num_iters([1, 2, 1]);
    let (r, log) = record!(pacmap, fit_with, six());
    r.expect("pacmap");
    assert_sequence(
        "pacmap",
        &log,
        &[
            exact(Phase::Neighbors, 1),
            exact(Phase::Affinities, 1),
            exact(Phase::Eigensolver, 2),
            exact(Phase::Optimization, 4),
        ],
    );
    assert!(log.iter().all(|p| p.objective.is_none()));
}

// ------------------------------------------------------------- row blocks

/// The number of rows in one block, as the public API shows it: the largest
/// `n` whose row phase has one unit. The size is not part of the interface, so
/// it is measured here, each probe stopping at the phase's entry.
fn row_block() -> usize {
    let blocks = |n: usize| {
        let mut total = None;
        let stopped = Dbscan::new().fit_with(Array2::zeros((n, 1)).view(), |p: &Progress| {
            total = Some(p.total);
            ControlFlow::Break(())
        });
        assert_eq!(stopped.map(drop), Err(ClusterError::Interrupted));
        match total {
            Some(Total::Exact(blocks)) => blocks,
            other => panic!("{n} rows: {other:?}"),
        }
    };
    let mut over = 2;
    while blocks(over) == 1 {
        over *= 2;
        assert!(over <= 1 << 20, "no second block");
    }
    let mut under = over / 2;
    while over - under > 1 {
        let middle = usize::midpoint(under, over);
        if blocks(middle) == 1 {
            under = middle;
        } else {
            over = middle;
        }
    }
    assert_eq!(blocks(3 * under), 3);
    assert_eq!(blocks(3 * under + 1), 4);
    under
}

/// [`overlapping`], with every row from `from` on moved into one tight group
/// far from the rest. Those rows are each other's neighbours, so a fit shows
/// it if the distances among them are wrong.
fn with_tail(n: usize, from: usize) -> Array2<f64> {
    let mut x = overlapping(n, 3);
    for ((i, j), v) in x.indexed_iter_mut() {
        if i >= from {
            *v = 500.0 + *v / 4.0 + ((i * 7 + j * 3) % 11) as f64 / 9.0;
        }
    }
    x
}

/// `f` of a model: it fixes the type of the closure's argument.
fn on<M, T>(model: &M, f: impl Fn(&M) -> T) -> T {
    f(model)
}

/// Observed fits take the row phases in blocks. Above one block, the result
/// must still be that of `fit`, and each row phase must count its blocks. The
/// cheapest estimator also checks the two edges of the count: exactly one
/// block, and a third.
#[test]
fn row_phases_of_more_than_one_block_are_bit_identical_and_counted() {
    let block = row_block();
    // `$of` lists what the fit computed; the arrays are compared whole.
    macro_rules! check {
        ($name:literal, $sizes:expr, $params:expr, |$m:ident| $of:expr, $($phase:ident),+) => {
            for (n, blocks) in $sizes {
                let x = with_tail(n, n - 40);
                let params = $params;
                let plain = params.fit(x.view()).expect($name);
                let (r, log) = record!(params, fit_with, x);
                let observed = r.expect($name);
                assert!(
                    on(&plain, |$m| $of) == on(&observed, |$m| $of),
                    "{} n={n}: observed fit differs",
                    $name
                );
                for phase in [$(Phase::$phase),+] {
                    let steps: Vec<_> = log
                        .iter()
                        .filter(|p| p.phase == phase)
                        .map(|p| (p.step, p.total))
                        .collect();
                    let wanted: Vec<_> =
                        (0..=blocks).map(|s| (s, Total::Exact(blocks))).collect();
                    assert_eq!(steps, wanted, "{} n={n} {phase}", $name);
                }
            }
        };
    }
    // Enough rows past the boundary for the second block to hold pairs.
    let two = [(block + 40, 2)];
    let edges = [(block, 1), (block + 1, 2), (2 * block + 40, 3)];
    check!(
        "dbscan",
        edges,
        Dbscan::new().eps(0.9),
        |m| (m.labels().clone(), m.core_sample_indices().clone()),
        Neighbors
    );
    check!(
        "ward",
        two,
        Agglomerative::new().n_clusters(3),
        |m| (m.labels().clone(), m.distances().clone()),
        Neighbors
    );
    check!(
        "hdbscan",
        two,
        Hdbscan::new(),
        |m| (m.labels().clone(), m.probabilities().clone()),
        Neighbors
    );
    check!(
        "tsne",
        two,
        Tsne::new().n_iter(2),
        |m| (m.embedding().clone(), m.kl_divergence().to_bits()),
        Neighbors,
        Affinities
    );
    check!(
        "umap",
        two,
        Umap::new().n_epochs(2).init(UmapInit::Random),
        |m| m.embedding().clone(),
        Neighbors
    );
    check!(
        "pacmap",
        two,
        Pacmap::new().num_iters([1, 1, 1]).init(PacmapInit::Random),
        |m| (m.embedding().clone(), m.pairs().clone()),
        Neighbors,
        Affinities
    );
}

/// The two Gram-matrix estimators solve a dense `n x n` problem afterwards, so
/// only their row phase is run here.
#[test]
fn gram_matrix_rows_of_more_than_one_block_are_counted() {
    let x = overlapping(row_block() + 1, 3);
    let wanted: Vec<_> = (0..=2).map(|s| (Phase::Neighbors, s)).collect();
    let mut log = Vec::new();
    let mut stop_at_solver = |p: &Progress| {
        log.push((p.phase, p.step));
        if p.phase == Phase::Eigensolver {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    };
    let error = Mds::new().fit_with(x.view(), &mut stop_at_solver);
    assert_eq!(error.unwrap_err(), MdsError::Interrupted);
    assert_eq!(log[..3], wanted[..]);
    assert_eq!(log[3], (Phase::Eigensolver, 0));
    log.clear();
    let mut stop_at_solver = |p: &Progress| {
        log.push((p.phase, p.step));
        if p.phase == Phase::Eigensolver {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    };
    let error = KernelPca::new().fit_with(x.view(), &mut stop_at_solver);
    assert_eq!(error.unwrap_err(), KernelPcaError::Interrupted);
    assert_eq!(log[..3], wanted[..]);
    assert_eq!(log.len(), 4);
}

/// The neighbour graph of Isomap and spectral embedding is its own row phase.
#[test]
fn neighbour_graph_rows_of_more_than_one_block_are_counted() {
    // A thin strip, so that the graph is connected at any block size.
    let x = Array2::from_shape_fn((row_block() + 1, 2), |(i, j)| {
        let i = i as f64;
        if j == 0 {
            i * 0.1
        } else {
            (i * 0.618_034).fract()
        }
    });
    let isomap = Isomap::new().n_neighbors(10);
    let spectral = SpectralEmbedding::new().n_neighbors(10);
    for next in [Phase::ShortestPaths, Phase::Eigensolver] {
        let mut log = Vec::new();
        let observer = |p: &Progress| {
            log.push((p.phase, p.step));
            if p.phase == next {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        };
        let error = if next == Phase::ShortestPaths {
            isomap.fit_with(x.view(), observer).map(drop)
        } else {
            spectral.fit_with(x.view(), observer).map(drop)
        };
        assert_eq!(error.unwrap_err(), ManifoldError::Interrupted);
        let mut wanted: Vec<_> = (0..=2).map(|s| (Phase::Neighbors, s)).collect();
        wanted.push((next, 0));
        assert_eq!(log, wanted);
    }
}

// -------------------------------------------------------------- stop rule

#[test]
fn every_estimator_stopped_at_once_returns_interrupted_and_says_so() {
    let x = six();
    let mut calls = 0;
    macro_rules! check {
        ($params:expr, $fit_with:ident, $error:path) => {{
            let before = calls;
            let result = $params.$fit_with(x.view(), |_: &Progress| {
                calls += 1;
                ControlFlow::Break(())
            });
            assert_eq!(calls, before + 1, "called again after Break");
            let error = result.map(drop).unwrap_err();
            assert_eq!(error, $error);
            assert_eq!(
                error.to_string(),
                "the fit was stopped before it had a usable model"
            );
        }};
    }
    check!(Pca::new(), fit_with, PcaError::Interrupted);
    check!(Pca::new(), fit_transform_with, PcaError::Interrupted);
    check!(TruncatedSvd::new(), fit_with, SvdError::Interrupted);
    check!(
        TruncatedSvd::new(),
        fit_transform_with,
        SvdError::Interrupted
    );
    check!(
        Ppca::new().n_components(1),
        fit_with,
        PpcaError::Interrupted
    );
    check!(
        Ppca::new().n_components(1).solver(PpcaSolver::Em),
        fit_transform_with,
        PpcaError::Interrupted
    );
    check!(KernelPca::new(), fit_with, KernelPcaError::Interrupted);
    check!(
        KernelPca::new(),
        fit_transform_with,
        KernelPcaError::Interrupted
    );
    check!(Mds::new(), fit_with, MdsError::Interrupted);
    check!(Mds::new(), fit_transform_with, MdsError::Interrupted);
    let isomap = Isomap::new().n_neighbors(3);
    check!(isomap, fit_with, ManifoldError::Interrupted);
    check!(isomap, fit_transform_with, ManifoldError::Interrupted);
    let spectral = SpectralEmbedding::new().n_neighbors(3);
    check!(spectral, fit_with, ManifoldError::Interrupted);
    check!(spectral, fit_transform_with, ManifoldError::Interrupted);
    let pacmap = Pacmap::new().n_neighbors(2);
    check!(pacmap, fit_with, PacmapError::Interrupted);
    check!(pacmap, fit_transform_with, PacmapError::Interrupted);
    let tsne = Tsne::new().perplexity(1.5);
    check!(tsne, fit_with, TsneError::Interrupted);
    check!(tsne, fit_transform_with, TsneError::Interrupted);
    let umap = Umap::new().n_neighbors(2);
    check!(umap, fit_with, UmapError::Interrupted);
    check!(umap, fit_transform_with, UmapError::Interrupted);
    check!(
        KMeans::new().n_clusters(2),
        fit_with,
        ClusterError::Interrupted
    );
    check!(
        KMeans::new().n_clusters(2),
        fit_predict_with,
        ClusterError::Interrupted
    );
    check!(Dbscan::new(), fit_with, ClusterError::Interrupted);
    check!(Dbscan::new(), fit_predict_with, ClusterError::Interrupted);
    check!(Agglomerative::new(), fit_with, ClusterError::Interrupted);
    check!(
        Agglomerative::new(),
        fit_predict_with,
        ClusterError::Interrupted
    );
    check!(
        GaussianMixture::new().n_components(2),
        fit_with,
        ClusterError::Interrupted
    );
    check!(
        GaussianMixture::new().n_components(2),
        fit_predict_with,
        ClusterError::Interrupted
    );
    let hdbscan = Hdbscan::new().min_cluster_size(2);
    check!(hdbscan, fit_with, HdbscanError::Interrupted);
    check!(hdbscan, fit_predict_with, HdbscanError::Interrupted);
    assert_eq!(calls, 30);
}

#[test]
fn a_stopped_isomap_is_interrupted_at_every_checkpoint_never_an_mds_error() {
    let x = overlapping(12, 3);
    let isomap = Isomap::new().n_neighbors(5);
    let (r, log) = record!(isomap, fit_with, x);
    r.expect("isomap");
    assert!(log.iter().any(|p| p.phase == Phase::Eigensolver));
    for index in 0..log.len() {
        let mut seen = 0;
        let error = isomap
            .fit_with(x.view(), |_| {
                seen += 1;
                if seen > index {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            })
            .unwrap_err();
        assert_eq!(error, ManifoldError::Interrupted, "event {index}");
        assert_eq!(seen, index + 1, "called after Break");
    }
}

#[test]
fn a_stop_between_row_blocks_ends_the_fit_there() {
    let x = overlapping(2 * row_block() + 88, 3);
    let mut log = Vec::new();
    let error = Dbscan::new()
        .fit_with(x.view(), |p| {
            log.push((p.segment, p.step));
            if p.step == 1 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        })
        .unwrap_err();
    assert_eq!(error, ClusterError::Interrupted);
    assert_eq!(log, [(0, 0), (0, 1)]);
}

/// Whichever checkpoint the observer breaks at, the observer is not called
/// again and the fit answers: `Interrupted`, or a model that says it was
/// stopped. Identical points make every solver after the row phase trivially
/// converged, so no later checkpoint is there to catch a stop that was let
/// through.
#[test]
fn a_stop_at_the_last_checkpoint_of_a_trivial_fit_is_not_lost() {
    let x = Array2::<f64>::zeros((4, 2));
    macro_rules! check {
        ($name:literal, $params:expr, $error:path) => {{
            let params = $params;
            let (r, log) = record!(params, fit_with, x);
            r.expect($name);
            assert_eq!(log.last().map(|p| p.step), Some(1), "{}: {log:?}", $name);
            for index in 0..log.len() {
                let mut seen = 0;
                let result = params.fit_with(x.view(), |_| {
                    seen += 1;
                    if seen > index {
                        ControlFlow::Break(())
                    } else {
                        ControlFlow::Continue(())
                    }
                });
                assert_eq!(result.map(drop), Err($error), "{} event {index}", $name);
                assert_eq!(seen, index + 1);
            }
        }};
    }
    check!("mds", Mds::new().n_components(1), MdsError::Interrupted);
}

/// Break at the entry and at the last unit of every segment of a fit: it
/// answers `Interrupted`, or with a model that says it was stopped, and the
/// observer is not called again. These fits go through the nested solvers,
/// where a stop could be taken for a failure and recovered from.
#[test]
fn a_stop_inside_a_nested_solver_is_never_taken_for_a_failure() {
    macro_rules! check {
        ($name:literal, $params:expr, $x:expr, $error:path, $needs:expr) => {{
            let params = $params;
            let x = $x;
            let (r, log) = record!(params, fit_with, x);
            r.expect($name);
            let needs: fn(&Progress) -> bool = $needs;
            assert!(log.iter().any(needs), "{}: route not reached", $name);
            let ends: Vec<usize> = (0..log.len())
                .filter(|&i| log[i].step == 0 || log.get(i + 1).is_none_or(|next| next.step == 0))
                .collect();
            for index in ends {
                let mut seen = 0;
                let result = params.fit_with(x.view(), |_| {
                    seen += 1;
                    if seen > index {
                        ControlFlow::Break(())
                    } else {
                        ControlFlow::Continue(())
                    }
                });
                match result {
                    Ok(model) => assert!(model.stopped_early(), "{} event {index}", $name),
                    Err(error) => assert_eq!(error, $error, "{} event {index}", $name),
                }
                assert_eq!(seen, index + 1, "{}: called after Break", $name);
            }
        }};
    }
    let pacmap = || Pacmap::new().n_neighbors(4).num_iters([1, 1, 1]);
    // More than 100 features: a truncated SVD when no wider than long, a Gram
    // matrix otherwise.
    check!(
        "pacmap, reduced by SVD",
        pacmap(),
        overlapping(104, 102),
        PacmapError::Interrupted,
        |p| p.phase == Phase::Eigensolver && p.total == Total::Exact(102)
    );
    check!(
        "pacmap, reduced by Gram matrix",
        pacmap(),
        overlapping(20, 102),
        PacmapError::Interrupted,
        |p| p.phase == Phase::Eigensolver && p.total == Total::Exact(20)
    );
    // Six tight groups, so six graph components: their centroids are laid out
    // by an eigensolve of their own, then each component by another. The
    // groups are near enough for the centroid affinities to be nonzero.
    let groups = Array2::from_shape_fn((48, 3), |(i, j)| {
        let centre = if j == 0 { (i % 6) as f64 * 1.5 } else { 0.0 };
        centre + ((i * 13 + j * 5) % 17) as f64 / 200.0
    });
    check!(
        "umap, several components",
        Umap::new().n_neighbors(4).n_epochs(2),
        groups,
        UmapError::Interrupted,
        |p| p.phase == Phase::Eigensolver && p.total == Total::Exact(6)
    );
    // A long chain above the dense limit: the block solver, which takes more
    // than one restart cycle on its clustered eigenvalues.
    let chain = Array2::from_shape_fn((600, 2), |(i, j)| {
        if j == 0 {
            i as f64
        } else {
            (i as f64 * 0.618_034).fract()
        }
    });
    check!(
        "umap, block solver",
        Umap::new().n_neighbors(4).n_epochs(2),
        chain,
        UmapError::Interrupted,
        |p| p.phase == Phase::Eigensolver && matches!(p.total, Total::AtMost(_)) && p.step > 0
    );
}

/// Stop after unit `k` of the first Optimization segment.
fn after(k: usize) -> impl FnMut(&Progress) -> ControlFlow<()> {
    stop_when(move |p| p.phase == Phase::Optimization && p.step == k)
}

#[test]
fn a_stopped_umap_keeps_its_schedule_and_can_transform() {
    let x = six();
    let umap = Umap::new().n_neighbors(2).n_epochs(200);
    let stopped = umap.fit_with(x.view(), after(5)).expect("model");
    assert!(stopped.stopped_early());
    assert_eq!(stopped.n_epochs_run(), 5);
    // The learning rate decays over the 200 epochs asked for, not over 5.
    let short = umap.n_epochs(5).fit(x.view()).expect("fit");
    assert_eq!(short.n_epochs_run(), 5);
    assert!(!short.stopped_early());
    assert_ne!(stopped.embedding(), short.embedding());
    // New points go beside the triangle they came from, in the stopped layout.
    let new = array![[0.4, 0.4], [8.4, 8.4]];
    let placed = stopped.transform(new.view()).expect("transform");
    assert_eq!(placed.dim(), (2, 2));
    let layout = stopped.embedding();
    for (point, own) in [(0, 0..3), (1, 3..6)] {
        let distance = |i: usize| {
            (&placed.row(point) - &layout.row(i))
                .mapv(|v| v * v)
                .sum()
                .sqrt()
        };
        let nearest = (0..6)
            .min_by(|&a, &b| distance(a).total_cmp(&distance(b)))
            .expect("six");
        assert!(own.contains(&nearest), "point {point} beside row {nearest}");
    }
}

#[test]
fn a_stop_on_the_last_budgeted_unit_returns_the_whole_fit_flagged() {
    let x = six();
    let umap = Umap::new().n_neighbors(2).n_epochs(7);
    let full = umap.fit(x.view()).expect("fit");
    let stopped = umap.fit_with(x.view(), after(7)).expect("model");
    assert!(stopped.stopped_early() && !full.stopped_early());
    assert_eq!((stopped.n_epochs_run(), full.n_epochs_run()), (7, 7));
    assert_eq!(stopped.embedding(), full.embedding());
    let pacmap = Pacmap::new().n_neighbors(2).num_iters([2, 2, 2]);
    let full = pacmap.fit(x.view()).expect("fit");
    let stopped = pacmap.fit_with(x.view(), after(6)).expect("model");
    assert!(stopped.stopped_early() && !full.stopped_early());
    assert_eq!((stopped.n_iter(), full.n_iter()), (6, 6));
    assert_eq!(stopped.embedding(), full.embedding());
    // An observer that never stops leaves every flag down.
    let on = |_: &Progress| ControlFlow::Continue(());
    assert!(!umap.fit_with(x.view(), on).expect("fit").stopped_early());
    assert!(!pacmap.fit_with(x.view(), on).expect("fit").stopped_early());
    let tsne = Tsne::new().perplexity(1.5).n_iter(4);
    assert!(!tsne.fit_with(x.view(), on).expect("fit").stopped_early());
    let kmeans = KMeans::new().n_clusters(2);
    assert!(!kmeans.fit_with(x.view(), on).expect("fit").stopped_early());
    let gmm = GaussianMixture::new().n_components(2);
    assert!(!gmm.fit_with(x.view(), on).expect("fit").stopped_early());
    let ppca = Ppca::new().n_components(1);
    assert!(!ppca.fit_with(x.view(), on).expect("fit").stopped_early());
    let em = ppca.solver(PpcaSolver::Em);
    assert!(!em.fit_with(x.view(), on).expect("fit").stopped_early());
}

#[test]
fn a_stopped_pacmap_stops_at_that_iteration_of_the_original_schedule() {
    let x = overlapping(20, 3);
    let pacmap = Pacmap::new().n_neighbors(4).num_iters([6, 6, 6]);
    let mut previous = None;
    for k in 1..=18 {
        let stopped = pacmap
            .fit_with(
                x.view(),
                stop_when(move |p| p.phase == Phase::Optimization && p.step == k),
            )
            .expect("model");
        assert!(stopped.stopped_early());
        assert_eq!(stopped.n_iter(), k);
        assert_eq!(stopped.pairs(), pacmap.fit(x.view()).expect("fit").pairs());
        assert_ne!(Some(stopped.embedding().clone()), previous, "unit {k}");
        previous = Some(stopped.embedding().clone());
    }
}

/// The conveniences return the stopped model's own result.
#[test]
fn stopped_conveniences_return_what_the_stopped_model_holds() {
    let x = overlapping(30, 3);
    let tsne = Tsne::new().perplexity(5.0).n_iter(40);
    assert_eq!(
        tsne.fit_transform_with(x.view(), after(3)).expect("ft"),
        tsne.fit_with(x.view(), after(3))
            .expect("fit")
            .into_embedding()
    );
    let umap = Umap::new().n_neighbors(6).n_epochs(40);
    assert_eq!(
        umap.fit_transform_with(x.view(), after(3)).expect("ft"),
        umap.fit_with(x.view(), after(3))
            .expect("fit")
            .into_embedding()
    );
    let pacmap = Pacmap::new().n_neighbors(4);
    assert_eq!(
        pacmap.fit_transform_with(x.view(), after(3)).expect("ft"),
        pacmap
            .fit_with(x.view(), after(3))
            .expect("fit")
            .into_embedding()
    );
    let ppca = Ppca::new().solver(PpcaSolver::Em).tol(1e-300);
    let model = ppca.fit_with(x.view(), after(2)).expect("fit");
    assert_eq!(
        ppca.fit_transform_with(x.view(), after(2)).expect("ft"),
        model.transform(x.view()).expect("transform")
    );
    let kmeans = KMeans::new().n_clusters(3).tol(0.0);
    assert_eq!(
        kmeans.fit_predict_with(x.view(), after(1)).expect("fp"),
        kmeans
            .fit_with(x.view(), after(1))
            .expect("fit")
            .into_labels()
    );
    let gmm = GaussianMixture::new().n_components(3).tol(0.0);
    let model = gmm.fit_with(x.view(), after(1)).expect("fit");
    assert_eq!(
        gmm.fit_predict_with(x.view(), after(1)).expect("fp"),
        model.predict(x.view()).expect("predict")
    );
}

// --------------------------------------------------------------- restarts

/// Stop at unit `step` of run `index`'s Optimization (0 is its entry).
fn at_run(index: usize, step: usize) -> impl FnMut(&Progress) -> ControlFlow<()> {
    stop_when(move |p| {
        p.phase == Phase::Optimization
            && p.restart.is_some_and(|r| r.index == index)
            && p.step == step
    })
}

/// Stop at the first event of run `index`: the best of the runs before it.
fn before_run(index: usize) -> impl FnMut(&Progress) -> ControlFlow<()> {
    stop_when(move |p| p.restart.is_some_and(|r| r.index == index))
}

/// A stop inside a later run chooses between the finished runs' winner and
/// the current run's last completed iteration. Both sides are reconstructed
/// from outside: the winner by stopping as the next run begins, the current
/// run's bound from the objective its next iteration reports.
#[test]
fn a_stopped_gmm_returns_the_better_of_the_finished_runs_and_the_current_one() {
    let x = overlapping(60, 2);
    let (mut earlier_won, mut current_won) = (0, 0);
    for seed in 0..12 {
        let gmm = GaussianMixture::new()
            .n_components(6)
            .n_init(3)
            .max_iter(40)
            .random_state(seed);
        let (r, log) = record!(gmm, fit_with, x);
        r.expect("gmm");
        for run in 1..3 {
            let winner = gmm.fit_with(x.view(), before_run(run)).expect("winner");
            let bounds: Vec<f64> = log
                .iter()
                .filter(|p| p.phase == Phase::Optimization)
                .filter(|p| p.restart.is_some_and(|r| r.index == run))
                .filter_map(|p| p.objective)
                .collect();
            // Entering the run's loop is before its first candidate.
            let entry = gmm.fit_with(x.view(), at_run(run, 0)).expect("winner");
            assert_eq!(entry.means(), winner.means());
            // bounds[k] is the bound after k iterations.
            for (k, &bound) in bounds.iter().enumerate().skip(1) {
                let stopped = gmm.fit_with(x.view(), at_run(run, k)).expect("model");
                assert!(stopped.stopped_early());
                if bound > winner.lower_bound() {
                    current_won += 1;
                    assert_eq!(
                        stopped.lower_bound().to_bits(),
                        bound.to_bits(),
                        "seed {seed} run {run} iteration {k}"
                    );
                    assert_eq!(stopped.n_iter(), k);
                    assert!(!stopped.converged());
                } else {
                    earlier_won += 1;
                    assert_eq!(stopped.means(), winner.means(), "seed {seed} {run} {k}");
                    assert_eq!(stopped.n_iter(), winner.n_iter());
                    assert_eq!(stopped.converged(), winner.converged());
                    assert_eq!(
                        stopped.lower_bound().to_bits(),
                        winner.lower_bound().to_bits()
                    );
                }
            }
        }
    }
    assert!(
        earlier_won > 20 && current_won > 20,
        "{earlier_won} {current_won}"
    );
}

/// k-means reports no objective, so its rule is checked by its consequences:
/// a stop in a later run returns either the finished runs' winner or a
/// strictly better truncated run, and a longer run never returns worse.
#[test]
fn a_stopped_kmeans_never_does_worse_than_its_finished_runs() {
    let x = overlapping(60, 2);
    let (mut earlier_won, mut current_won) = (0, 0);
    for seed in 0..40 {
        let kmeans = KMeans::new()
            .n_clusters(6)
            .n_init(3)
            .tol(0.0)
            .random_state(seed);
        let (r, log) = record!(kmeans, fit_with, x);
        let full = r.expect("k-means");
        for run in 1..3 {
            let winner = kmeans.fit_with(x.view(), before_run(run)).expect("winner");
            let steps = log
                .iter()
                .filter(|p| p.phase == Phase::Optimization)
                .filter(|p| p.restart.is_some_and(|r| r.index == run))
                .count()
                - 1;
            let mut previous = winner.inertia();
            for k in 1..=steps {
                let stopped = kmeans.fit_with(x.view(), at_run(run, k)).expect("model");
                assert!(stopped.stopped_early());
                assert!(stopped.inertia() <= previous * (1.0 + 1e-12));
                previous = stopped.inertia();
                if stopped.cluster_centers() == winner.cluster_centers() {
                    earlier_won += 1;
                    assert_eq!(stopped.n_iter(), winner.n_iter());
                } else {
                    current_won += 1;
                    assert!(stopped.inertia() < winner.inertia());
                    assert_eq!(stopped.n_iter(), k);
                }
            }
            // The run's last unit leaves the same candidates as the next
            // run's entry, or as the unstopped fit.
            let last = kmeans
                .fit_with(x.view(), at_run(run, steps))
                .expect("model");
            let next = if run == 2 {
                full.clone()
            } else {
                kmeans
                    .fit_with(x.view(), before_run(run + 1))
                    .expect("next")
            };
            assert_eq!(last.cluster_centers(), next.cluster_centers());
            assert_eq!(last.labels(), next.labels());
        }
    }
    assert!(
        earlier_won > 20 && current_won > 10,
        "{earlier_won} {current_won}"
    );
}

/// Every run of two far-apart triangles reaches the same inertia, in either
/// label order. The earlier run keeps a tie, stopped or not.
#[test]
fn restart_ties_keep_the_earlier_run() {
    let x = six();
    let mut orders = [false; 2];
    for seed in 0..16 {
        let kmeans = KMeans::new().n_clusters(2).n_init(1).random_state(seed);
        let first = kmeans.fit(x.view()).expect("fit");
        orders[usize::try_from(first.labels()[0]).expect("label")] = true;
        let restarted = kmeans.n_init(4);
        let full = restarted.fit(x.view()).expect("fit");
        assert_eq!(full.labels(), first.labels(), "seed {seed}");
        for run in 1..4 {
            for step in 1..=2 {
                let mut hit = false;
                let stopped = restarted
                    .fit_with(x.view(), |p| {
                        if at_run(run, step)(p).is_break() {
                            hit = true;
                            ControlFlow::Break(())
                        } else {
                            ControlFlow::Continue(())
                        }
                    })
                    .expect("model");
                assert!(hit);
                assert_eq!(stopped.labels(), first.labels(), "seed {seed} run {run}");
            }
        }
    }
    assert_eq!(orders, [true, true], "both label orders occur");
}

/// The mixture's counterpart of the k-means tie: with two far-apart triangles
/// runs reach the same bound, bit for bit, with the components in either
/// order. Wherever the bound is no better than the first run's, the first
/// run's order must be the one returned, stopped or not.
#[test]
fn mixture_restart_ties_keep_the_earlier_run() {
    let x = six();
    let mut orders = [false; 2];
    let mut ties = 0;
    for seed in 0..32 {
        let gmm = GaussianMixture::new()
            .n_components(2)
            .n_init(1)
            .random_state(seed);
        let first = gmm.fit(x.view()).expect("fit");
        orders[usize::from(first.means()[[0, 0]] > first.means()[[1, 0]])] = true;
        let same_bound =
            |m: &GaussianMixtureModel| m.lower_bound().to_bits() == first.lower_bound().to_bits();
        let restarted = gmm.n_init(4);
        let (r, log) = record!(restarted, fit_with, x);
        let full = r.expect("fit");
        if same_bound(&full) {
            assert_eq!(full.means(), first.means(), "seed {seed}");
            ties += 1;
        }
        for run in 1..4 {
            let last = log
                .iter()
                .filter(|p| p.phase == Phase::Optimization)
                .filter(|p| p.restart.is_some_and(|r| r.index == run))
                .map(|p| p.step)
                .max()
                .expect("steps");
            let stopped = restarted
                .fit_with(x.view(), at_run(run, last))
                .expect("model");
            if same_bound(&stopped) {
                assert_eq!(stopped.means(), first.means(), "seed {seed} run {run}");
            }
        }
    }
    assert_eq!(orders, [true, true], "both component orders occur");
    assert!(ties > 16, "{ties}");
}
