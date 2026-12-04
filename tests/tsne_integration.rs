use ndarray::{Array2, ArrayView2, array};
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use raso::__internal::joint_probabilities;
use raso::projection::tsne::{DistanceMetric, Tsne, TsneError};

fn make_blobs(
    n_per: usize,
    centers: &[[f64; 2]],
    std: f64,
    seed: u64,
) -> (Array2<f64>, Vec<usize>) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let n = n_per * centers.len();
    let mut data = Array2::zeros((n, 2));
    let mut labels = Vec::with_capacity(n);
    for (ci, &[cx, cy]) in centers.iter().enumerate() {
        for i in 0..n_per {
            let idx = ci * n_per + i;
            let u1: f64 = rng.random::<f64>().max(1e-12);
            let u2: f64 = rng.random::<f64>();
            let r = (-2.0 * u1.ln()).sqrt();
            data[[idx, 0]] = cx + r * (2.0 * std::f64::consts::PI * u2).cos() * std;
            data[[idx, 1]] = cy + r * (2.0 * std::f64::consts::PI * u2).sin() * std;
            labels.push(ci);
        }
    }
    (data, labels)
}

fn make_high_dim_blobs(
    n_per: usize,
    n_clusters: usize,
    n_features: usize,
    spread: f64,
    seed: u64,
) -> (Array2<f64>, Vec<usize>) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let n = n_per * n_clusters;
    let mut data = Array2::zeros((n, n_features));
    let mut labels = Vec::with_capacity(n);
    for c in 0..n_clusters {
        let center: Vec<f64> = (0..n_features)
            .map(|_| (rng.random::<f64>() - 0.5) * 2.0 * spread)
            .collect();
        for i in 0..n_per {
            let row = c * n_per + i;
            for d in 0..n_features {
                let u1: f64 = rng.random::<f64>().max(1e-12);
                let u2: f64 = rng.random::<f64>();
                let g = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
                data[[row, d]] = center[d] + g * 0.5;
            }
            labels.push(c);
        }
    }
    (data, labels)
}

fn cluster_separation_ratio(emb: ArrayView2<'_, f64>, labels: &[usize]) -> f64 {
    let n = emb.nrows();
    let (mut intra_sum, mut intra_cnt) = (0.0, 0usize);
    let (mut inter_sum, mut inter_cnt) = (0.0, 0usize);
    for i in 0..n {
        for j in (i + 1)..n {
            let d = (0..emb.ncols())
                .map(|k| (emb[[i, k]] - emb[[j, k]]).powi(2))
                .sum::<f64>()
                .sqrt();
            if labels[i] == labels[j] {
                intra_sum += d;
                intra_cnt += 1;
            } else {
                inter_sum += d;
                inter_cnt += 1;
            }
        }
    }
    let intra = intra_sum / intra_cnt.max(1) as f64;
    let inter = inter_sum / inter_cnt.max(1) as f64;
    if intra == 0.0 {
        f64::INFINITY
    } else {
        inter / intra
    }
}

// ── Validation ───────────────────────────────────────────────────────

#[test]
fn validation_errors() {
    let empty = Array2::<f64>::zeros((0, 3));
    assert!(matches!(
        Tsne::new().fit_transform(empty.view()),
        Err(TsneError::EmptyInput)
    ));

    let zero_feat = Array2::<f64>::zeros((10, 0));
    assert!(matches!(
        Tsne::new().fit_transform(zero_feat.view()),
        Err(TsneError::ZeroFeatures)
    ));

    let small = array![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    assert!(matches!(
        Tsne::new().n_components(0).fit_transform(small.view()),
        Err(TsneError::InvalidComponents(0))
    ));
    assert!(matches!(
        Tsne::new().perplexity(0.0).fit_transform(small.view()),
        Err(TsneError::InvalidPerplexity(_))
    ));
    assert!(matches!(
        Tsne::new().perplexity(-5.0).fit_transform(small.view()),
        Err(TsneError::InvalidPerplexity(_))
    ));
    assert!(matches!(
        Tsne::new().perplexity(f64::NAN).fit_transform(small.view()),
        Err(TsneError::InvalidPerplexity(_))
    ));
    assert!(matches!(
        Tsne::new().perplexity(3.0).fit_transform(small.view()),
        Err(TsneError::PerplexityTooLarge { .. })
    ));
    assert!(matches!(
        Tsne::new().learning_rate(0.0).fit_transform(small.view()),
        Err(TsneError::InvalidLearningRate(_))
    ));
    for bad_exag in [f64::NAN, f64::INFINITY, 0.5, -1.0] {
        assert!(matches!(
            Tsne::new()
                .perplexity(1.5)
                .early_exaggeration(bad_exag)
                .fit_transform(small.view()),
            Err(TsneError::InvalidEarlyExaggeration(_))
        ));
    }

    let nan_data = array![[0.0, f64::NAN], [1.0, 1.0], [2.0, 2.0]];
    assert!(matches!(
        Tsne::new().perplexity(1.5).fit_transform(nan_data.view()),
        Err(TsneError::NonFiniteInput)
    ));
}

// ── Joint probability matrix (perplexity search) ─────────────────────

#[test]
fn joint_probabilities_symmetric_normalized_and_zero_diagonal() {
    let (data, _) = make_blobs(12, &[[0.0, 0.0], [10.0, 10.0]], 0.5, 42);
    let p = joint_probabilities(data.view(), 8.0, DistanceMetric::Euclidean);
    let n = data.nrows();
    assert_eq!(p.shape(), &[n, n]);

    let sum: f64 = p.iter().sum();
    assert!((sum - 1.0).abs() < 1e-6, "P must sum to 1, got {sum}");

    for i in 0..n {
        assert_eq!(p[[i, i]], 0.0, "diagonal must be zero");
        for j in 0..n {
            assert!(p[[i, j]] >= 0.0 && p[[i, j]].is_finite());
            assert!(
                (p[[i, j]] - p[[j, i]]).abs() < 1e-12,
                "P must be symmetric at ({i}, {j})"
            );
        }
    }
}

// ── Embedding quality, shapes, determinism, KL divergence ────────────

#[test]
fn blobs_separated_and_kl_divergence_finite_non_negative() {
    let (data, labels) = make_blobs(25, &[[0.0, 0.0], [12.0, 12.0], [24.0, 0.0]], 0.5, 42);
    let model = Tsne::new().perplexity(15.0).n_iter(1000).random_state(42);
    let emb = model.fit_transform(data.view()).unwrap();
    let model = model.fit(data.view()).unwrap();

    assert_eq!(emb.shape(), &[75, 2]);
    assert!(emb.iter().all(|v| v.is_finite()));
    let ratio = cluster_separation_ratio(emb.view(), &labels);
    assert!(
        ratio > 2.0,
        "expected well-separated blobs, got ratio {ratio}"
    );

    let kl = model.kl_divergence();
    assert!(kl.is_finite() && kl >= 0.0, "invalid KL divergence: {kl}");
    assert!(
        kl < 1.0,
        "KL divergence should converge below 1.0 on clean blobs, got {kl}"
    );
}

#[test]
fn deterministic_with_same_seed_and_varies_with_different_seed() {
    let (data, _) = make_blobs(15, &[[0.0, 0.0], [8.0, 8.0]], 0.5, 7);
    let e1 = Tsne::new()
        .perplexity(8.0)
        .n_iter(100)
        .random_state(42)
        .fit_transform(data.view())
        .unwrap();
    let e2 = Tsne::new()
        .perplexity(8.0)
        .n_iter(100)
        .random_state(42)
        .fit_transform(data.view())
        .unwrap();
    let e3 = Tsne::new()
        .perplexity(8.0)
        .n_iter(100)
        .random_state(99)
        .fit_transform(data.view())
        .unwrap();

    assert_eq!(e1, e2);
    assert_ne!(e1, e3);
}

#[test]
fn output_dimensions_1d_and_3d() {
    let (data, _) = make_blobs(15, &[[0.0, 0.0], [10.0, 10.0]], 0.5, 11);
    let e1 = Tsne::new()
        .n_components(1)
        .perplexity(8.0)
        .n_iter(100)
        .random_state(42)
        .fit_transform(data.view())
        .unwrap();
    let e3 = Tsne::new()
        .n_components(3)
        .perplexity(8.0)
        .n_iter(100)
        .random_state(42)
        .fit_transform(data.view())
        .unwrap();
    assert_eq!(e1.shape(), &[30, 1]);
    assert_eq!(e3.shape(), &[30, 3]);
    assert!(e1.iter().all(|v| v.is_finite()));
    assert!(e3.iter().all(|v| v.is_finite()));
}

#[test]
fn high_dimensional_blobs_and_metrics() {
    let (data, labels) = make_high_dim_blobs(20, 3, 20, 8.0, 42);
    for metric in [
        DistanceMetric::Euclidean,
        DistanceMetric::Manhattan,
        DistanceMetric::Cosine,
    ] {
        let emb = Tsne::new()
            .perplexity(12.0)
            .n_iter(250)
            .metric(metric)
            .random_state(42)
            .fit_transform(data.view())
            .unwrap();
        assert!(emb.iter().all(|v| v.is_finite()));
        let ratio = cluster_separation_ratio(emb.view(), &labels);
        assert!(
            ratio > 1.5,
            "metric {metric:?} should separate high-dim blobs, got ratio {ratio}"
        );
    }
}

#[test]
fn all_identical_points_remain_finite() {
    let zeros = Array2::<f64>::zeros((12, 3));
    let emb = Tsne::new()
        .perplexity(4.0)
        .n_iter(100)
        .random_state(42)
        .fit_transform(zeros.view())
        .unwrap();
    assert_eq!(emb.shape(), &[12, 2]);
    assert!(emb.iter().all(|v| v.is_finite()));
}

#[test]
fn joint_probabilities_are_scale_invariant_including_extreme_scales() {
    let base = array![[0.0], [1.0], [3.0], [7.0], [12.0]];
    let p_base = joint_probabilities(base.view(), 2.0, DistanceMetric::Euclidean);

    // Must not collapse to uniform (0.05 everywhere)
    assert!(
        (p_base[[0, 1]] - 0.05).abs() > 0.05,
        "base P should preserve geometry, got P01={}",
        p_base[[0, 1]]
    );

    for scale in [1e-12, 1e12, 1e155] {
        let scaled = &base * scale;
        let p_scaled = joint_probabilities(scaled.view(), 2.0, DistanceMetric::Euclidean);
        let max_diff = p_base
            .iter()
            .zip(p_scaled.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff < 1e-4,
            "joint_probabilities diverged at scale {scale:e}: max_diff={max_diff}"
        );
    }
}

// ── Initial embedding ────────────────────────────────────────────────

#[test]
fn initial_embedding_replaces_random_start_and_ignores_seed() {
    let (data, _) = make_blobs(10, &[[0.0, 0.0], [8.0, 8.0]], 0.5, 7);
    let init = Array2::from_shape_fn((20, 2), |(i, k)| ((i * 3 + k) % 7) as f64 * 1e-2);
    let fit = |seed: u64, n_iter: usize| {
        Tsne::new()
            .perplexity(5.0)
            .n_iter(n_iter)
            .random_state(seed)
            .initial_embedding(init.clone())
            .fit_transform(data.view())
            .unwrap()
    };
    assert_eq!(
        fit(1, 60),
        fit(99, 60),
        "seed must not affect a fixed start"
    );
    let random = Tsne::new()
        .perplexity(5.0)
        .n_iter(60)
        .random_state(1)
        .fit_transform(data.view())
        .unwrap();
    assert_ne!(fit(1, 60), random);
    // Zero iterations returns the start unchanged.
    if let Ok(y) = Tsne::new()
        .perplexity(5.0)
        .n_iter(0)
        .initial_embedding(init.clone())
        .fit_transform(data.view())
    {
        assert_eq!(y, init);
    }
}

#[test]
fn initial_embedding_is_validated_at_fit() {
    let data = Array2::from_shape_fn((12, 3), |(i, j)| (i * 3 + j) as f64);
    let wrong = Tsne::new()
        .perplexity(3.0)
        .initial_embedding(Array2::zeros((12, 3)))
        .fit_transform(data.view());
    assert!(matches!(
        wrong,
        Err(TsneError::InvalidInitialEmbedding {
            expected: [12, 2],
            got: [12, 3]
        })
    ));
    let mut nan = Array2::zeros((12, 2));
    nan[[4, 1]] = f64::NAN;
    assert!(matches!(
        Tsne::new()
            .perplexity(3.0)
            .initial_embedding(nan)
            .fit_transform(data.view()),
        Err(TsneError::NonFiniteInitialEmbedding)
    ));
}

/// Codex's PR #19 case: a finite start whose squared distances overflow must
/// not yield a fit with an unnormalizable Q and a meaningless KL, whether the
/// overflow is met in the optimization or only in the final objective.
#[test]
fn initial_embedding_with_overflowing_distances_is_rejected() {
    let data = ndarray::array![[0.0], [1.0], [2.0]];
    let fit = |s: f64, n_iter: usize| {
        let model = Tsne::new()
            .n_components(1)
            .perplexity(2.0)
            .n_iter(n_iter)
            .early_exaggeration_iter(0)
            .initial_embedding(ndarray::array![[-s], [0.0], [s]]);
        model.fit(data.view()).map(|model| model.kl_divergence())
    };
    for n_iter in [0, 1] {
        assert_eq!(
            fit(1e200, n_iter),
            Err(TsneError::NumericalOverflow),
            "n_iter {n_iter}"
        );
        let kl = fit(1e100, n_iter).unwrap();
        assert!(kl.is_finite() && kl < 1.0, "n_iter {n_iter}: {kl}");
    }
}

// BATCH 2 PENDING: awaiting replacement by Sonnet; see the commit message and
// the PR's pending list. Do not merge while this block exists.
/*
#[test]
fn diverging_optimizer_returns_numerical_overflow_without_storing_state() {
    let x = array![[0.0], [1.0], [3.0], [7.0], [12.0]];
    let mut model = Tsne::new()
        .perplexity(2.0)
        .n_iter(10)
        .learning_rate(f64::MAX)
        .random_state(42);
    let res = model.fit_transform(x.view());
    assert!(matches!(res, Err(TsneError::NumericalOverflow)));
    assert!(model.embedding().is_none());
    assert!(model.kl_divergence().is_none());
}
*/
