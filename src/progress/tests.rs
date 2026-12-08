//! Stage 2D's in-crate proofs: every fit route is unchanged by an observer,
//! the event log keeps the segment contract, and stops land where the
//! documentation says.

use super::{Phase, Progress, Restart, Total};
use crate::cluster::{
    Agglomerative, CovarianceType, Dbscan, GaussianMixture, Hdbscan, KMeans, Linkage,
};
use crate::projection::{
    Isomap, Kernel, KernelPca, Mds, Pacmap, PacmapInit, Pca, Ppca, PpcaSolver, PpcaStop,
    SpectralEmbedding, TruncatedSvd, Tsne, Umap, UmapInit,
};
use ndarray::Array2;
use std::ops::ControlFlow;

type Observer<'a> = &'a mut dyn FnMut(&Progress) -> ControlFlow<()>;
type Outcome = Result<String, String>;

/// Deterministic normal-ish numbers from a 64-bit LCG (no libm).
fn noise(seed: u64, count: usize) -> Vec<f64> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            let mut sum = 0.0;
            for _ in 0..12 {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                sum += (state >> 11) as f64 / (1u64 << 53) as f64;
            }
            sum - 6.0
        })
        .collect()
}

/// Three overlapping blobs: one connected neighbour graph.
fn blobs() -> Array2<f64> {
    let z = noise(7, 60 * 4);
    Array2::from_shape_fn((60, 4), |(i, j)| (i % 3) as f64 * 1.5 + z[i * 4 + j])
}

/// Two blobs far apart: a disconnected neighbour graph.
fn separated() -> Array2<f64> {
    let z = noise(11, 40 * 3);
    Array2::from_shape_fn((40, 3), |(i, j)| {
        (i % 2) as f64 * 100.0 + 0.3 * z[i * 3 + j]
    })
}

/// Wide input, so PaCMAP's SVD reduction runs.
fn wide() -> Array2<f64> {
    let z = noise(13, 30 * 120);
    Array2::from_shape_vec((30, 120), z).expect("shape")
}

fn distances(x: &Array2<f64>) -> Array2<f64> {
    let n = x.nrows();
    Array2::from_shape_fn((n, n), |(i, j)| {
        x.row(i)
            .iter()
            .zip(x.row(j).iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt()
    })
}

fn affinity(x: &Array2<f64>) -> Array2<f64> {
    distances(x).mapv(|d| if d == 0.0 { 0.0 } else { 1.0 / (1.0 + d * d) })
}

/// A fit route: run plainly, or with an observer. Both return the model's
/// full `{:#?}` (every field; f64 Debug round-trips exactly), or the error.
struct Case {
    name: &'static str,
    plain: Box<dyn Fn() -> Outcome>,
    observed: Box<dyn Fn(Observer<'_>) -> Outcome>,
}

macro_rules! case {
    ($name:expr, $est:expr, $fit:ident, $with:ident, $input:expr) => {{
        let est = $est;
        let input = $input;
        let (est2, input2) = (est.clone(), input.clone());
        Case {
            name: $name,
            plain: Box::new(move || {
                est.$fit(input.view())
                    .map(|m| format!("{m:#?}"))
                    .map_err(|e| format!("{e:?}"))
            }),
            observed: Box::new(move |observer: Observer<'_>| {
                est2.$with(input2.view(), observer)
                    .map(|m| format!("{m:#?}"))
                    .map_err(|e| format!("{e:?}"))
            }),
        }
    }};
}

fn cases() -> Vec<Case> {
    let x = blobs();
    let poly = Kernel::Polynomial {
        gamma: 0.5,
        degree: 2,
        coef0: 1.0,
    };
    vec![
        case!("pca", Pca::new().n_components(2), fit, fit_with, x.clone()),
        case!(
            "pca.ft",
            Pca::new(),
            fit_transform,
            fit_transform_with,
            x.clone()
        ),
        case!("svd", TruncatedSvd::new(), fit, fit_with, x.clone()),
        case!(
            "svd.ft",
            TruncatedSvd::new(),
            fit_transform,
            fit_transform_with,
            x.clone()
        ),
        case!("kpca.rbf", KernelPca::new(), fit, fit_with, x.clone()),
        case!(
            "kpca.poly",
            KernelPca::new().kernel(poly),
            fit,
            fit_with,
            x.clone()
        ),
        case!(
            "kpca.ft",
            KernelPca::new(),
            fit_transform,
            fit_transform_with,
            x.clone()
        ),
        case!("ppca.closed", Ppca::new(), fit, fit_with, x.clone()),
        case!(
            "ppca.em",
            Ppca::new().solver(PpcaSolver::Em),
            fit,
            fit_with,
            x.clone()
        ),
        case!(
            "ppca.em.ft",
            Ppca::new().solver(PpcaSolver::Em).max_iter(7),
            fit_transform,
            fit_transform_with,
            x.clone()
        ),
        case!("mds", Mds::new(), fit, fit_with, x.clone()),
        case!(
            "mds.ft",
            Mds::new(),
            fit_transform,
            fit_transform_with,
            x.clone()
        ),
        case!(
            "mds.dist",
            Mds::new(),
            fit_distances,
            fit_distances_with,
            distances(&x)
        ),
        case!(
            "mds.dist.ft",
            Mds::new(),
            fit_transform_distances,
            fit_transform_distances_with,
            distances(&x)
        ),
        case!(
            "spectral",
            SpectralEmbedding::new().n_neighbors(10),
            fit,
            fit_with,
            x.clone()
        ),
        case!(
            "spectral.ft",
            SpectralEmbedding::new().n_neighbors(10),
            fit_transform,
            fit_transform_with,
            x.clone()
        ),
        case!(
            "spectral.aff",
            SpectralEmbedding::new(),
            fit_affinity,
            fit_affinity_with,
            affinity(&x)
        ),
        case!(
            "spectral.aff.ft",
            SpectralEmbedding::new(),
            fit_transform_affinity,
            fit_transform_affinity_with,
            affinity(&x)
        ),
        case!(
            "isomap",
            Isomap::new().n_neighbors(10),
            fit,
            fit_with,
            x.clone()
        ),
        case!(
            "isomap.ft",
            Isomap::new().n_neighbors(10),
            fit_transform,
            fit_transform_with,
            x.clone()
        ),
        case!(
            "pacmap.pca",
            Pacmap::new().n_neighbors(5),
            fit,
            fit_with,
            x.clone()
        ),
        case!(
            "pacmap.random",
            Pacmap::new().n_neighbors(5).init(PacmapInit::Random),
            fit,
            fit_with,
            x.clone()
        ),
        case!(
            "pacmap.wide",
            Pacmap::new().n_neighbors(5),
            fit,
            fit_with,
            wide()
        ),
        case!(
            "pacmap.ft",
            Pacmap::new().n_neighbors(5),
            fit_transform,
            fit_transform_with,
            x.clone()
        ),
        case!(
            "tsne",
            Tsne::new().perplexity(5.0).n_iter(60),
            fit,
            fit_with,
            x.clone()
        ),
        case!(
            "tsne.init",
            Tsne::new()
                .perplexity(5.0)
                .n_iter(30)
                .initial_embedding(Array2::from_shape_fn((60, 2), |(i, j)| {
                    (i * 2 + j) as f64 * 1e-3
                })),
            fit,
            fit_with,
            x.clone()
        ),
        case!(
            "tsne.ft",
            Tsne::new().perplexity(5.0).n_iter(30),
            fit_transform,
            fit_transform_with,
            x.clone()
        ),
        case!(
            "umap.spectral",
            Umap::new().n_neighbors(8).n_epochs(40),
            fit,
            fit_with,
            x.clone()
        ),
        case!(
            "umap.random",
            Umap::new()
                .n_neighbors(8)
                .n_epochs(40)
                .init(UmapInit::Random),
            fit,
            fit_with,
            x.clone()
        ),
        case!(
            "umap.disconnected",
            Umap::new().n_neighbors(5).n_epochs(20),
            fit,
            fit_with,
            separated()
        ),
        case!(
            "umap.ft",
            Umap::new().n_neighbors(8).n_epochs(20),
            fit_transform,
            fit_transform_with,
            x.clone()
        ),
        case!(
            "hdbscan",
            Hdbscan::new().min_cluster_size(5),
            fit,
            fit_with,
            x.clone()
        ),
        case!(
            "hdbscan.fp",
            Hdbscan::new().min_cluster_size(5),
            fit_predict,
            fit_predict_with,
            x.clone()
        ),
        case!(
            "kmeans",
            KMeans::new().n_clusters(3),
            fit,
            fit_with,
            x.clone()
        ),
        case!(
            "kmeans.restarts",
            KMeans::new().n_clusters(3).n_init(4),
            fit,
            fit_with,
            x.clone()
        ),
        case!(
            "kmeans.fp",
            KMeans::new().n_clusters(3),
            fit_predict,
            fit_predict_with,
            x.clone()
        ),
        case!("dbscan", Dbscan::new().eps(1.5), fit, fit_with, x.clone()),
        case!(
            "dbscan.fp",
            Dbscan::new().eps(1.5),
            fit_predict,
            fit_predict_with,
            x.clone()
        ),
        case!(
            "agglomerative.ward",
            Agglomerative::new().n_clusters(3),
            fit,
            fit_with,
            x.clone()
        ),
        case!(
            "agglomerative.single",
            Agglomerative::new().n_clusters(3).linkage(Linkage::Single),
            fit,
            fit_with,
            x.clone()
        ),
        case!(
            "agglomerative.fp",
            Agglomerative::new().n_clusters(3),
            fit_predict,
            fit_predict_with,
            x.clone()
        ),
        case!(
            "gmm.full",
            GaussianMixture::new().n_components(3),
            fit,
            fit_with,
            x.clone()
        ),
        case!(
            "gmm.diag.restarts",
            GaussianMixture::new()
                .n_components(3)
                .covariance_type(CovarianceType::Diag)
                .n_init(3),
            fit,
            fit_with,
            x.clone()
        ),
        case!(
            "gmm.fp",
            GaussianMixture::new().n_components(3),
            fit_predict,
            fit_predict_with,
            x
        ),
    ]
}

/// Record every event and continue.
fn record(case: &Case) -> (Outcome, Vec<Progress>) {
    let mut log = Vec::new();
    let outcome = (case.observed)(&mut |p| {
        log.push(*p);
        ControlFlow::Continue(())
    });
    (outcome, log)
}

/// The segment contract, checked on a complete (unstopped) log.
fn assert_segments(name: &str, log: &[Progress]) {
    let mut expected_segment = 0;
    let mut current: Option<Progress> = None;
    for p in log {
        if p.step == 0 {
            if let Some(c) = current {
                if let Total::Exact(t) = c.total {
                    assert_eq!(c.step, t, "{name}: segment {} ended early", c.segment);
                }
            }
            assert_eq!(
                p.segment, expected_segment,
                "{name}: segments are 0, 1, 2, ..."
            );
            expected_segment += 1;
        } else {
            let c = current.unwrap_or_else(|| panic!("{name}: a step before any entry"));
            assert_eq!(p.segment, c.segment, "{name}: a step outside its segment");
            assert_eq!(p.step, c.step + 1, "{name}: steps rise by one");
            assert_eq!(p.total, c.total, "{name}: total is fixed in a segment");
            assert_eq!(p.phase, c.phase, "{name}: phase is fixed in a segment");
            assert_eq!(
                p.restart, c.restart,
                "{name}: restart is fixed in a segment"
            );
            if let Total::AtMost(t) = p.total {
                assert!(p.step <= t, "{name}: AtMost exceeded");
            }
        }
        current = Some(*p);
    }
    if let Some(c) = current {
        if let Total::Exact(t) = c.total {
            assert_eq!(c.step, t, "{name}: last segment ended early");
        }
    }
}

#[test]
fn every_route_is_bit_identical_with_an_observer() {
    for case in cases() {
        let plain = (case.plain)();
        let continued = (case.observed)(&mut |_| ControlFlow::Continue(()));
        let (recorded, log) = record(&case);
        assert!(plain.is_ok(), "{}: {plain:?}", case.name);
        assert_eq!(
            plain, continued,
            "{}: Continue changed the result",
            case.name
        );
        assert_eq!(
            plain, recorded,
            "{}: recording changed the result",
            case.name
        );
        assert!(!log.is_empty(), "{}: no events", case.name);
        assert_segments(case.name, &log);
    }
}

#[test]
fn event_logs_are_deterministic() {
    for case in cases() {
        assert_eq!(record(&case).1, record(&case).1, "{}", case.name);
    }
}

#[cfg(feature = "parallel")]
#[test]
fn event_logs_do_not_depend_on_the_thread_count() {
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool");
        pool.install(|| cases().iter().map(record).collect::<Vec<_>>())
    };
    let one = run(1);
    for threads in [2, 8] {
        assert_eq!(one, run(threads), "{threads} threads");
    }
}

/// The routes whose row phases are blocked and that stay cheap at
/// `ROW_BLOCK + 3` rows (the eigensolver routes are cubic in `n`), so a
/// blocked segment has two units: a full block and a three-row tail.
fn blocked_cases() -> Vec<Case> {
    let n = super::ROW_BLOCK + 3;
    let z = noise(17, n * 2);
    let x = Array2::from_shape_fn((n, 2), |(i, j)| (i % 4) as f64 * 3.0 + z[i * 2 + j]);
    vec![
        case!("dbscan", Dbscan::new().eps(0.5), fit, fit_with, x.clone()),
        case!("hdbscan", Hdbscan::new(), fit, fit_with, x.clone()),
        case!(
            "agglomerative.ward",
            Agglomerative::new().n_clusters(4),
            fit,
            fit_with,
            x.clone()
        ),
        case!(
            "tsne",
            Tsne::new().perplexity(10.0).n_iter(3),
            fit,
            fit_with,
            x.clone()
        ),
        case!(
            "umap",
            Umap::new().n_epochs(3).init(UmapInit::Random),
            fit,
            fit_with,
            x.clone()
        ),
        case!(
            "pacmap",
            Pacmap::new().num_iters([1, 1, 1]).init(PacmapInit::Random),
            fit,
            fit_with,
            x
        ),
    ]
}

#[test]
fn blocked_row_phases_are_bit_identical_across_a_block_boundary() {
    let cases = blocked_cases();
    let logs: Vec<_> = cases.iter().map(record).collect();
    for (case, (recorded, log)) in cases.iter().zip(&logs) {
        let plain = (case.plain)();
        assert!(plain.is_ok(), "{}: {plain:?}", case.name);
        assert_eq!(&plain, recorded, "{}: blocks changed the result", case.name);
        assert_segments(case.name, log);
        assert!(
            log.iter()
                .any(|p| p.total == Total::Exact(2) && p.step == 2),
            "{}: no two-block row segment completed",
            case.name
        );
    }
    #[cfg(feature = "parallel")]
    for threads in [1, 3] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool");
        let others = pool.install(|| blocked_cases().iter().map(record).collect::<Vec<_>>());
        assert_eq!(others, logs, "{threads} threads");
    }
}

/// Stop at the `index`-th event; return the outcome and the events seen.
fn stop_at(case: &Case, index: usize) -> (Outcome, Vec<Progress>) {
    let mut log = Vec::new();
    let outcome = (case.observed)(&mut |p| {
        log.push(*p);
        if log.len() > index {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    });
    (outcome, log)
}

/// Estimators that can return a model after a stop, and the phase whose
/// completed unit makes the first valid candidate.
fn partial(name: &str) -> bool {
    ["tsne", "umap", "pacmap", "kmeans", "gmm", "ppca.em"]
        .iter()
        .any(|p| name.starts_with(p))
}

#[test]
fn a_stop_at_any_event_ends_the_fit_and_lands_where_documented() {
    for case in cases() {
        let (_, full) = record(&case);
        // Every segment's entry, first unit and last unit, and every 13th
        // event: the boundaries where the rule changes, at a test-suite cost.
        let wanted = |i: usize| {
            let p = full[i];
            p.step <= 1 || full.get(i + 1).is_none_or(|q| q.segment != p.segment) || i % 13 == 0
        };
        for index in (0..full.len()).filter(|&i| wanted(i)) {
            let (outcome, log) = stop_at(&case, index);
            // The observer is never called again after Break.
            assert_eq!(
                log.len(),
                index + 1,
                "{} at {index}: called after Break",
                case.name
            );
            let at = log[index];
            // A valid candidate exists once an Optimization unit (or, for
            // k-means, a Lloyd iteration) has completed.
            let candidate = log
                .iter()
                .any(|p| p.phase == Phase::Optimization && p.step > 0);
            match &outcome {
                Err(e) if e == "Interrupted" => {
                    assert!(
                        !(partial(case.name) && candidate),
                        "{} at {index} ({at:?}): Interrupted after a valid candidate",
                        case.name
                    );
                }
                Ok(model) => {
                    assert!(
                        partial(case.name) && candidate,
                        "{} at {index} ({at:?}): a model without a valid candidate",
                        case.name
                    );
                    if !case.name.ends_with(".ft") && !case.name.ends_with(".fp") {
                        assert!(
                            model.contains("stopped_early: true"),
                            "{} at {index}: not flagged",
                            case.name
                        );
                    }
                }
                Err(e) => panic!("{} at {index}: unexpected error {e}", case.name),
            }
        }
    }
}

#[test]
fn single_run_stops_equal_a_shorter_budget() {
    let x = blobs();
    // t-SNE: a stop after k iterations is the n_iter = k fit.
    for k in [1, 7, 40] {
        let mut seen = 0;
        let stopped = Tsne::new()
            .perplexity(5.0)
            .n_iter(60)
            .fit_with(x.view(), |p| {
                if p.phase == Phase::Optimization && p.step == k {
                    seen += 1;
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            })
            .expect("stopped model");
        assert_eq!(seen, 1);
        let short = Tsne::new()
            .perplexity(5.0)
            .n_iter(k)
            .fit(x.view())
            .expect("fit");
        assert!(stopped.stopped_early() && !short.stopped_early());
        assert_eq!(stopped.n_iter(), k);
        assert_eq!(stopped.embedding(), short.embedding());
        assert_eq!(
            stopped.kl_divergence().to_bits(),
            short.kl_divergence().to_bits()
        );
    }
    // k-means, one run: a stop after k Lloyd iterations is the max_iter = k fit.
    let base = KMeans::new().n_clusters(3).n_init(1).tol(0.0);
    for k in [1, 2] {
        let stopped = base
            .clone()
            .max_iter(50)
            .fit_with(x.view(), stop_after_units(Phase::Optimization, k))
            .expect("model");
        let short = base.clone().max_iter(k).fit(x.view()).expect("fit");
        assert!(stopped.stopped_early());
        assert_eq!(stopped.n_iter(), k);
        assert_eq!(stopped.cluster_centers(), short.cluster_centers());
        assert_eq!(stopped.labels(), short.labels());
    }
    // GMM, one run.
    let base = GaussianMixture::new().n_components(3).n_init(1).tol(0.0);
    for k in [1, 3] {
        let stopped = base
            .clone()
            .max_iter(50)
            .fit_with(x.view(), stop_after_units(Phase::Optimization, k))
            .expect("model");
        let short = base.clone().max_iter(k).fit(x.view()).expect("fit");
        assert!(stopped.stopped_early());
        assert_eq!(stopped.n_iter(), k);
        assert_eq!(stopped.means(), short.means());
        assert_eq!(
            stopped.lower_bound().to_bits(),
            short.lower_bound().to_bits()
        );
        assert!(!stopped.converged());
    }
    // PPCA EM.
    let base = Ppca::new().solver(PpcaSolver::Em).tol(1e-300);
    for k in [1, 4] {
        let stopped = base
            .clone()
            .max_iter(50)
            .fit_with(x.view(), stop_after_units(Phase::Optimization, k))
            .expect("model");
        let short = base.clone().max_iter(k).fit(x.view()).expect("fit");
        assert!(stopped.stopped_early());
        assert_eq!(stopped.n_iter(), k);
        assert_eq!(stopped.stop_reason(), PpcaStop::Stopped);
        assert_eq!(short.stop_reason(), PpcaStop::MaxIter);
        assert_eq!(stopped.components(), short.components());
        assert_eq!(
            stopped.log_likelihood_history(),
            short.log_likelihood_history()
        );
    }
}

/// Stop after the `k`-th completed unit of the first segment of `phase`.
fn stop_after_units(phase: Phase, k: usize) -> impl FnMut(&Progress) -> ControlFlow<()> {
    let mut segment = None;
    move |p| {
        if p.phase == phase && segment.is_none() {
            segment = Some(p.segment);
        }
        if Some(p.segment) == segment && p.step == k {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    }
}

#[test]
fn a_stop_on_the_terminal_checkpoint_keeps_the_reason_reached() {
    let x = blobs();
    // PPCA EM: let it converge; stop on the converging update.
    let fit = Ppca::new()
        .solver(PpcaSolver::Em)
        .fit(x.view())
        .expect("fit");
    assert_eq!(fit.stop_reason(), PpcaStop::Converged);
    let k = fit.n_iter();
    let stopped = Ppca::new()
        .solver(PpcaSolver::Em)
        .fit_with(x.view(), stop_after_units(Phase::Optimization, k))
        .expect("model");
    assert!(stopped.stopped_early() && stopped.converged());
    assert_eq!(stopped.stop_reason(), PpcaStop::Converged);
    assert_eq!(stopped.components(), fit.components());
    // PPCA EM on its last allowed update: MaxIter, not Stopped.
    let stopped = Ppca::new()
        .solver(PpcaSolver::Em)
        .tol(1e-300)
        .max_iter(3)
        .fit_with(x.view(), stop_after_units(Phase::Optimization, 3))
        .expect("model");
    assert_eq!(stopped.stop_reason(), PpcaStop::MaxIter);
    assert!(stopped.stopped_early());
    // GMM: stop on the converging iteration keeps `converged`.
    let fit = GaussianMixture::new()
        .n_components(3)
        .fit(x.view())
        .expect("fit");
    assert!(fit.converged());
    let stopped = GaussianMixture::new()
        .n_components(3)
        .fit_with(
            x.view(),
            stop_after_units(Phase::Optimization, fit.n_iter()),
        )
        .expect("model");
    assert!(stopped.stopped_early() && stopped.converged());
    assert_eq!(stopped.means(), fit.means());
    // t-SNE on its final iteration: the unstopped result, flagged.
    let tsne = Tsne::new().perplexity(5.0).n_iter(10);
    let stopped = tsne
        .fit_with(x.view(), stop_after_units(Phase::Optimization, 10))
        .expect("model");
    let fit = tsne.fit(x.view()).expect("fit");
    assert!(stopped.stopped_early());
    assert_eq!(stopped.embedding(), fit.embedding());
}

#[test]
fn restarts_keep_the_best_valid_candidate_and_never_count_a_stop_as_a_failure() {
    let x = blobs();
    // Stop at the entry of restart 1's initialisation: restart 0 wins, whole.
    let stop_in_restart = |index: usize| {
        move |p: &Progress| {
            if p.restart.map(|r| r.index) == Some(index) && p.phase == Phase::Initialization {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        }
    };
    let one = KMeans::new()
        .n_clusters(3)
        .n_init(1)
        .fit(x.view())
        .expect("fit");
    let stopped = KMeans::new()
        .n_clusters(3)
        .n_init(4)
        .fit_with(x.view(), stop_in_restart(1))
        .expect("restart 0's model");
    assert!(stopped.stopped_early());
    assert_eq!(stopped.cluster_centers(), one.cluster_centers());
    assert_eq!(stopped.n_iter(), one.n_iter());
    // In restart 0's initialisation there is no candidate.
    let error = KMeans::new()
        .n_clusters(3)
        .n_init(4)
        .fit_with(x.view(), stop_in_restart(0))
        .expect_err("no candidate");
    assert_eq!(format!("{error:?}"), "Interrupted");
    // GMM: its nested k-means reports under GMM's restart, as Initialization.
    let gmm = GaussianMixture::new().n_components(3).n_init(3);
    let (_, log) = record(&case!("g", gmm.clone(), fit, fit_with, x.clone()));
    assert!(
        log.iter()
            .filter(|p| p.phase == Phase::Initialization)
            .all(|p| p.restart.is_some_and(|r| r.of == 3))
    );
    assert!(
        log.iter()
            .all(|p| p.phase != Phase::Optimization || p.restart.is_some_and(|r| r.of == 3))
    );
    let first = GaussianMixture::new()
        .n_components(3)
        .n_init(1)
        .fit(x.view())
        .expect("fit");
    let stopped = gmm
        .fit_with(x.view(), stop_in_restart(1))
        .expect("restart 0");
    assert!(stopped.stopped_early());
    assert_eq!(stopped.means(), first.means());
    assert_eq!(stopped.converged(), first.converged());
    let error = gmm
        .fit_with(x.view(), stop_in_restart(0))
        .expect_err("none");
    assert_eq!(format!("{error:?}"), "Interrupted");
    // Restart labels: 0-based, `of` = the effective run count.
    let fixed = KMeans::new()
        .n_clusters(3)
        .n_init(5)
        .init_centers(one.cluster_centers().clone());
    let (_, log) = record(&case!("k", fixed, fit, fit_with, x));
    assert!(
        log.iter()
            .all(|p| p.restart == Some(Restart { index: 0, of: 1 }))
    );
}

#[test]
fn a_stop_in_a_nested_solver_is_never_a_fallback() {
    // UMAP's spectral start, connected and disconnected: a stop in any
    // eigensolver segment is Interrupted, not a random start optimised on.
    for (umap, x) in [
        (Umap::new().n_neighbors(8).n_epochs(30), blobs()),
        (Umap::new().n_neighbors(5).n_epochs(30), separated()),
    ] {
        let (_, full) = record(&case!("u", umap.clone(), fit, fit_with, x.clone()));
        let solver_events: Vec<usize> = full
            .iter()
            .enumerate()
            .filter(|(_, p)| p.phase == Phase::Eigensolver)
            .map(|(i, _)| i)
            .collect();
        assert!(!solver_events.is_empty());
        for index in solver_events {
            let case = case!("u", umap.clone(), fit, fit_with, x.clone());
            let (outcome, log) = stop_at(&case, index);
            assert_eq!(outcome, Err("Interrupted".to_owned()), "event {index}");
            assert!(log.iter().all(|p| p.phase != Phase::Optimization));
        }
    }
    // PaCMAP: a stop in the PCA start or the SVD reduction is Interrupted.
    for x in [blobs(), wide()] {
        let case = case!("p", Pacmap::new().n_neighbors(5), fit, fit_with, x);
        let (_, full) = record(&case);
        for (index, p) in full.iter().enumerate() {
            if p.phase == Phase::Eigensolver {
                assert_eq!(stop_at(&case, index).0, Err("Interrupted".to_owned()));
            }
        }
    }
    // Isomap: a stop in the nested MDS is Interrupted, not ManifoldError::Mds.
    let case = case!("i", Isomap::new().n_neighbors(10), fit, fit_with, blobs());
    let (_, full) = record(&case);
    let last = full.len() - 1;
    assert_eq!(full[last].phase, Phase::Eigensolver);
    assert_eq!(stop_at(&case, last).0, Err("Interrupted".to_owned()));
}

#[test]
fn zero_work_fits_send_entry_events_only() {
    let x = blobs();
    let (outcome, log) = record(&case!(
        "t",
        Tsne::new().perplexity(5.0).n_iter(0),
        fit,
        fit_with,
        x.clone()
    ));
    assert!(outcome.is_ok());
    let last = log.last().expect("events");
    assert_eq!(
        (last.phase, last.step, last.total),
        (Phase::Optimization, 0, Total::Exact(0))
    );
    let (outcome, log) = record(&case!(
        "u",
        Umap::new().n_neighbors(8).n_epochs(0),
        fit,
        fit_with,
        x.clone()
    ));
    assert!(outcome.is_ok());
    let last = log.last().expect("events");
    assert_eq!(
        (last.phase, last.step, last.total),
        (Phase::Optimization, 0, Total::Exact(0))
    );
    let model = Umap::new()
        .n_neighbors(8)
        .n_epochs(0)
        .fit_with(x.view(), |_| ControlFlow::Continue(()))
        .expect("fit");
    assert_eq!(model.n_epochs_run(), 0);
    assert!(!model.stopped_early());
}

#[test]
fn a_panicking_observer_unwinds_and_the_next_fit_works() {
    let x = blobs();
    let tsne = Tsne::new().perplexity(5.0).n_iter(20);
    let before = format!("{:#?}", tsne.fit(x.view()).expect("fit"));
    let caught = std::panic::catch_unwind(|| {
        tsne.fit_with(x.view(), |p| {
            if p.phase == Phase::Optimization && p.step == 3 {
                panic!("observer bug");
            }
            ControlFlow::Continue(())
        })
    });
    assert!(caught.is_err());
    // The fit after the panic equals one made before it: nothing persisted.
    assert_eq!(format!("{:#?}", tsne.fit(x.view()).expect("fit")), before);
    let mut log = Vec::new();
    let watched = tsne
        .fit_with(x.view(), |p| {
            log.push(*p);
            ControlFlow::Continue(())
        })
        .expect("fit");
    assert_eq!(format!("{watched:#?}"), before);
    assert_eq!(
        log.first().map(|p| p.segment),
        Some(0),
        "segments restart at 0"
    );
}

#[test]
fn phase_names_are_the_shared_vocabulary() {
    let names: Vec<&str> = [
        Phase::Neighbors,
        Phase::Affinities,
        Phase::Initialization,
        Phase::Optimization,
        Phase::Eigensolver,
        Phase::ShortestPaths,
        Phase::Tree,
        Phase::Expansion,
    ]
    .iter()
    .map(|p| p.name())
    .collect();
    assert_eq!(
        names,
        [
            "neighbors",
            "affinities",
            "initialization",
            "optimization",
            "eigensolver",
            "shortest_paths",
            "tree",
            "expansion"
        ]
    );
    assert_eq!(Phase::ShortestPaths.to_string(), "shortest_paths");
}

#[test]
fn a_stop_latches_and_the_observer_is_never_called_again() {
    use super::{Checkpoints, Halt, Watch};
    let mut calls = 0;
    let mut checkpoints = Checkpoints::new(Watch(|_: &Progress| {
        calls += 1;
        ControlFlow::Break(())
    }));
    assert_eq!(
        checkpoints.enter(Phase::Optimization, Total::AtMost(5)),
        Err(Halt)
    );
    assert_eq!(checkpoints.step(), Err(Halt));
    assert_eq!(checkpoints.step_with(Some(1.0)), Err(Halt));
    assert_eq!(checkpoints.enter(Phase::Tree, Total::Unknown), Err(Halt));
    assert_eq!(calls, 1, "the observer ran after its Break");
}

#[test]
fn a_continue_never_latches() {
    use super::{Checkpoints, Watch};
    let mut log = Vec::new();
    let mut checkpoints = Checkpoints::new(Watch(|p: &Progress| {
        log.push((p.segment, p.step));
        ControlFlow::Continue(())
    }));
    for _ in 0..2 {
        assert_eq!(
            checkpoints.enter(Phase::Optimization, Total::Exact(2)),
            Ok(())
        );
        assert_eq!(checkpoints.step(), Ok(()));
        assert_eq!(checkpoints.step(), Ok(()));
    }
    assert_eq!(log, [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]);
}

// Work after a stop: the latch makes these invisible through the public API,
// so they are checked on the internals directly.

#[test]
fn row_blocks_stop_after_the_block_that_was_stopped() {
    use super::{Checkpoints, Halt, ROW_BLOCK, Watch, in_row_blocks};
    let mut blocks = 0;
    let mut checkpoints = Checkpoints::new(Watch(|p: &Progress| {
        if p.step == 1 {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    }));
    checkpoints
        .enter(Phase::Neighbors, Total::Exact(3))
        .expect("entry continues");
    let result = in_row_blocks(&mut checkpoints, 3 * ROW_BLOCK, |_| blocks += 1);
    assert_eq!(result, Err(Halt));
    assert_eq!(blocks, 1);
}

#[test]
fn a_nested_kmeans_stop_after_an_iteration_is_a_halt_not_a_model() {
    use super::{Checkpoints, Inner, Watch};
    use crate::cluster::kmeans::Role;
    let x = blobs();
    let est = KMeans::new().n_clusters(3).n_init(1).tol(0.0);
    let mut checkpoints = Checkpoints::new(Watch(|p: &Progress| {
        // The Lloyd loop reports as Initialization when nested.
        if p.segment == 1 && p.step == 1 {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    }));
    let result = est.fit_observed(x.view(), &mut checkpoints, Role::Nested);
    assert!(matches!(result, Err(Inner::Halt)), "{result:?}");
    // The same stop in a plain fit keeps the iteration it completed.
    let mut checkpoints = Checkpoints::new(Watch(|p: &Progress| {
        if p.segment == 1 && p.step == 1 {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    }));
    let model = est
        .fit_observed(x.view(), &mut checkpoints, Role::Fit)
        .expect("a completed iteration is a model");
    assert!(model.stopped_early());
    assert_eq!(model.n_iter(), 1);
}

/// Codex's PR #33 case: restart 1's first EM step leaves a covariance that is
/// not positive definite (reg_covar = 0), so its finalization fails after a
/// stop there. Seed 7 since greedy k-means++ seeding (0.4.1); it was 6, and
/// many seeds give such a restart.
fn singular_restart() -> (Array2<f64>, GaussianMixture) {
    let x = ndarray::array![
        [6., 2.],
        [1., 5.],
        [0., 3.],
        [1., 5.],
        [1., 1.],
        [5., 5.],
        [3., 0.],
        [6., 5.],
        [5., 3.],
        [0., 4.],
        [3., 0.],
        [0., 1.],
        [4., 1.],
        [2., 5.],
        [2., 6.],
        [6., 6.]
    ];
    let gmm = GaussianMixture::new()
        .n_components(4)
        .covariance_type(CovarianceType::Full)
        .max_iter(10)
        .tol(0.)
        .reg_covar(0.)
        .random_state(7);
    (x, gmm)
}

#[test]
fn a_failed_finalization_after_a_stop_is_the_error_and_starts_no_restart() {
    use crate::cluster::ClusterError;
    let (x, gmm) = singular_restart();
    for n_init in [2, 3] {
        let mut log = Vec::new();
        let result = gmm.clone().n_init(n_init).fit_with(x.view(), |p| {
            log.push(*p);
            if p.phase == Phase::Optimization
                && p.restart.map(|r| r.index) == Some(1)
                && p.step == 1
            {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        });
        assert!(
            matches!(result, Err(ClusterError::NumericalError(_))),
            "n_init = {n_init}: {result:?}"
        );
        // Restart 0 finished; the stop came in restart 1; nothing later began.
        assert_eq!(
            log.iter().filter_map(|p| p.restart.map(|r| r.index)).max(),
            Some(1),
            "n_init = {n_init}"
        );
        assert_eq!(
            log.last().map(|p| (p.phase, p.step)),
            Some((Phase::Optimization, 1))
        );
    }
    // The same stop without a later restart: the ordinary error as well.
    let alone = gmm
        .clone()
        .random_state(7u64.wrapping_add(0x9e37_79b9_7f4a_7c15))
        .n_init(1)
        .fit_with(x.view(), stop_after_units(Phase::Optimization, 1));
    assert!(
        matches!(alone, Err(ClusterError::NumericalError(_))),
        "{alone:?}"
    );
    // Without the stop, restart 1 is an ordinary failed restart, and the fit
    // keeps restart 0's candidate.
    let unstopped = gmm.n_init(2).fit(x.view()).expect("restart 0 succeeds");
    assert!(!unstopped.stopped_early());
}

#[test]
fn some_fits_send_no_events_and_ceilings_need_not_be_reached() {
    // HDBSCAN with fewer rows than min_cluster_size, and MDS given all-zero
    // distances, return without a checkpoint: no event at all.
    let few = blobs().slice(ndarray::s![..4, ..]).to_owned();
    let (_, log) = record(&case!(
        "h",
        Hdbscan::new().min_cluster_size(5),
        fit,
        fit_with,
        few
    ));
    assert!(log.is_empty(), "{log:?}");
    let zero = Array2::<f64>::zeros((10, 10));
    let (outcome, log) = record(&case!(
        "m",
        Mds::new(),
        fit_distances,
        fit_distances_with,
        zero
    ));
    assert!(outcome.is_ok(), "{outcome:?}");
    assert!(log.is_empty(), "{log:?}");
    // From the points themselves, MDS still reports its distances, and then
    // no eigensolver segment.
    let same = Array2::from_elem((10, 3), 1.5);
    let (_, log) = record(&case!("m", Mds::new(), fit, fit_with, same));
    assert!(log.iter().all(|p| p.phase == Phase::Neighbors), "{log:?}");
    // UMAP's block eigensolver on 101 identical points converges with only
    // its entry event: an AtMost segment that never reaches its ceiling.
    let identical = Array2::from_elem((101, 3), 0.25);
    let (outcome, log) = record(&case!(
        "u",
        Umap::new().n_neighbors(100).n_epochs(5),
        fit,
        fit_with,
        identical
    ));
    assert!(outcome.is_ok(), "{outcome:?}");
    let solver: Vec<&Progress> = log
        .iter()
        .filter(|p| p.phase == Phase::Eigensolver)
        .collect();
    assert_eq!(solver.len(), 1, "{solver:?}");
    assert_eq!(solver[0].step, 0);
    assert!(matches!(solver[0].total, Total::AtMost(_)));
}
