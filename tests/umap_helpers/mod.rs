use ndarray::{Array2, ArrayView1, ArrayView2};
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use std::collections::HashSet;

/// Euclidean distance, for the quality measures below.
fn euclidean(a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// Deterministic RNG from a seed.
pub fn rng(seed: u64) -> ChaCha8Rng {
    ChaCha8Rng::seed_from_u64(seed)
}

/// Sample from N(mean, std) using Box-Muller.
fn normal(rng: &mut ChaCha8Rng, mean: f64, std: f64) -> f64 {
    let u1: f64 = rng.random();
    let u2: f64 = rng.random();
    let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
    mean + std * z
}

// ── Dataset generators ───────────────────────────────────────────────

/// Well-separated Gaussian blobs, like sklearn.datasets.make_blobs.
///
/// Returns (data, labels).
pub fn make_blobs(
    n_per_cluster: usize,
    centers: &[[f64; 2]],
    std: f64,
    seed: u64,
) -> (Array2<f64>, Vec<usize>) {
    let n_samples = n_per_cluster * centers.len();
    let mut data = Array2::zeros((n_samples, 2));
    let mut labels = Vec::with_capacity(n_samples);
    let mut rng = rng(seed);

    for (ci, center) in centers.iter().enumerate() {
        for i in 0..n_per_cluster {
            let row = ci * n_per_cluster + i;
            data[[row, 0]] = normal(&mut rng, center[0], std);
            data[[row, 1]] = normal(&mut rng, center[1], std);
            labels.push(ci);
        }
    }
    (data, labels)
}

/// Two interleaving half-moons.
pub fn make_moons(n_per_moon: usize, noise: f64, seed: u64) -> (Array2<f64>, Vec<usize>) {
    let n_samples = 2 * n_per_moon;
    let mut data = Array2::zeros((n_samples, 2));
    let mut labels = Vec::with_capacity(n_samples);
    let mut rng = rng(seed);

    for i in 0..n_per_moon {
        let angle = std::f64::consts::PI * (i as f64) / (n_per_moon as f64);
        data[[i, 0]] = angle.cos() + normal(&mut rng, 0.0, noise);
        data[[i, 1]] = angle.sin() + normal(&mut rng, 0.0, noise);
        labels.push(0);
    }
    for i in 0..n_per_moon {
        let angle = std::f64::consts::PI * (i as f64) / (n_per_moon as f64);
        data[[n_per_moon + i, 0]] = 1.0 - angle.cos() + normal(&mut rng, 0.0, noise);
        data[[n_per_moon + i, 1]] = 0.5 - angle.sin() + normal(&mut rng, 0.0, noise);
        labels.push(1);
    }
    (data, labels)
}

/// Two concentric circles.
pub fn make_circles(
    n_per_circle: usize,
    noise: f64,
    factor: f64,
    seed: u64,
) -> (Array2<f64>, Vec<usize>) {
    let n_samples = 2 * n_per_circle;
    let mut data = Array2::zeros((n_samples, 2));
    let mut labels = Vec::with_capacity(n_samples);
    let mut rng = rng(seed);

    for i in 0..n_per_circle {
        let angle = 2.0 * std::f64::consts::PI * (i as f64) / (n_per_circle as f64);
        data[[i, 0]] = angle.cos() + normal(&mut rng, 0.0, noise);
        data[[i, 1]] = angle.sin() + normal(&mut rng, 0.0, noise);
        labels.push(0);
    }
    for i in 0..n_per_circle {
        let angle = 2.0 * std::f64::consts::PI * (i as f64) / (n_per_circle as f64);
        data[[n_per_circle + i, 0]] = factor * angle.cos() + normal(&mut rng, 0.0, noise);
        data[[n_per_circle + i, 1]] = factor * angle.sin() + normal(&mut rng, 0.0, noise);
        labels.push(1);
    }
    (data, labels)
}

/// Swiss roll in 3D.
pub fn make_swiss_roll(n_samples: usize, noise: f64, seed: u64) -> (Array2<f64>, Vec<f64>) {
    let mut data = Array2::zeros((n_samples, 3));
    let mut t_values = Vec::with_capacity(n_samples);
    let mut rng = rng(seed);

    for i in 0..n_samples {
        let t = 1.5 * std::f64::consts::PI * (1.0 + 2.0 * (i as f64) / (n_samples as f64));
        data[[i, 0]] = t * t.cos() + normal(&mut rng, 0.0, noise);
        data[[i, 1]] = 10.0 * rng.random::<f64>();
        data[[i, 2]] = t * t.sin() + normal(&mut rng, 0.0, noise);
        t_values.push(t);
    }
    (data, t_values)
}

/// Random Gaussian data in high dimensions.
pub fn make_high_dim(n_samples: usize, n_features: usize, seed: u64) -> Array2<f64> {
    let mut data = Array2::zeros((n_samples, n_features));
    let mut rng = rng(seed);
    for i in 0..n_samples {
        for j in 0..n_features {
            data[[i, j]] = normal(&mut rng, 0.0, 1.0);
        }
    }
    data
}

/// High-dimensional data with embedded cluster structure.
pub fn make_high_dim_blobs(
    n_per_cluster: usize,
    n_clusters: usize,
    n_features: usize,
    cluster_sep: f64,
    seed: u64,
) -> (Array2<f64>, Vec<usize>) {
    let n_samples = n_per_cluster * n_clusters;
    let mut data = Array2::zeros((n_samples, n_features));
    let mut labels = Vec::with_capacity(n_samples);
    let mut rng = rng(seed);

    for ci in 0..n_clusters {
        for i in 0..n_per_cluster {
            let row = ci * n_per_cluster + i;
            for j in 0..n_features {
                let center = if j < n_clusters {
                    cluster_sep * (ci == j) as u8 as f64
                } else {
                    0.0
                };
                data[[row, j]] = normal(&mut rng, center, 0.5);
            }
            labels.push(ci);
        }
    }
    (data, labels)
}

// ── Evaluation metrics ───────────────────────────────────────────────

/// Trustworthiness metric (Venna & Kaski, 2006).
///
/// Measures how well local neighborhoods are preserved:
/// 1.0 = perfect, lower = worse. Ranges from (0, 1].
/// k is the neighborhood size to evaluate.
pub fn trustworthiness(
    original: ArrayView2<'_, f64>,
    embedding: ArrayView2<'_, f64>,
    k: usize,
) -> f64 {
    let n = original.nrows();
    assert_eq!(n, embedding.nrows());
    if k >= n - 1 {
        return 1.0;
    }

    let orig_knn = knn_indices(original, k);
    let emb_knn = knn_indices(embedding, k);

    let mut penalty = 0.0;
    for i in 0..n {
        let orig_set: HashSet<usize> = orig_knn[i].iter().copied().collect();
        let orig_ranks = rank_by_distance(original, i);
        for &j in &emb_knn[i] {
            if !orig_set.contains(&j) {
                let r = orig_ranks[j];
                if r > k {
                    penalty += (r - k) as f64;
                }
            }
        }
    }

    let norm = 2.0 / (n as f64 * k as f64 * (2.0 * n as f64 - 3.0 * k as f64 - 1.0));
    1.0 - norm * penalty
}

/// Returns the indices of the k nearest neighbors for each row.
fn knn_indices(data: ArrayView2<'_, f64>, k: usize) -> Vec<Vec<usize>> {
    let n = data.nrows();
    (0..n)
        .map(|i| {
            let mut dists: Vec<(usize, f64)> = (0..n)
                .filter(|&j| j != i)
                .map(|j| {
                    let d = euclidean(data.row(i), data.row(j));
                    (j, d)
                })
                .collect();
            dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
            dists.iter().take(k).map(|(idx, _)| *idx).collect()
        })
        .collect()
}

/// Returns a map from point index to rank by distance from point i.
fn rank_by_distance(data: ArrayView2<'_, f64>, i: usize) -> Vec<usize> {
    let n = data.nrows();
    let mut dists: Vec<(usize, f64)> = (0..n)
        .map(|j| {
            let d = if i == j {
                f64::MAX
            } else {
                euclidean(data.row(i), data.row(j))
            };
            (j, d)
        })
        .collect();
    dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
    let mut ranks = vec![0; n];
    for (rank, (idx, _)) in dists.iter().enumerate() {
        ranks[*idx] = rank;
    }
    ranks
}

/// Mean distance between all pairs of points sharing a label.
pub fn mean_intra_cluster_distance(data: ArrayView2<'_, f64>, labels: &[usize]) -> f64 {
    let n = data.nrows();
    let mut total = 0.0;
    let mut count = 0usize;
    for i in 0..n {
        for j in (i + 1)..n {
            if labels[i] == labels[j] {
                total += euclidean(data.row(i), data.row(j));
                count += 1;
            }
        }
    }
    if count == 0 {
        0.0
    } else {
        total / count as f64
    }
}

/// Mean distance between all pairs of points with different labels.
pub fn mean_inter_cluster_distance(data: ArrayView2<'_, f64>, labels: &[usize]) -> f64 {
    let n = data.nrows();
    let mut total = 0.0;
    let mut count = 0usize;
    for i in 0..n {
        for j in (i + 1)..n {
            if labels[i] != labels[j] {
                total += euclidean(data.row(i), data.row(j));
                count += 1;
            }
        }
    }
    if count == 0 {
        0.0
    } else {
        total / count as f64
    }
}

/// Silhouette-like cluster separation ratio: inter / intra.
/// Higher is better (clusters are more separated).
pub fn cluster_separation_ratio(data: ArrayView2<'_, f64>, labels: &[usize]) -> f64 {
    let intra = mean_intra_cluster_distance(data, labels);
    let inter = mean_inter_cluster_distance(data, labels);
    if intra == 0.0 {
        f64::INFINITY
    } else {
        inter / intra
    }
}
