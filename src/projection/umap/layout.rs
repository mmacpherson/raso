use ndarray::Array2;
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;

use super::graph::FuzzyGraph;
use crate::progress::{Checkpoints, Halt, Observe, Phase, Total};

/// Optimize the low-dimensional embedding via stochastic gradient descent,
/// from the starting `embedding` (`n_vertices` rows), drawing negative
/// samples from `rng`.
///
/// Uses the cross-entropy objective from UMAP: attractive forces between
/// connected vertices and repulsive forces from negative sampling.
#[allow(
    clippy::too_many_arguments,
    reason = "the UMAP layout parameters, passed through unchanged"
)]
pub(crate) fn optimize_layout_from<O: Observe>(
    mut embedding: Array2<f64>,
    graph: &FuzzyGraph,
    n_epochs: usize,
    a: f64,
    b: f64,
    initial_alpha: f64,
    negative_sample_rate: usize,
    rng: &mut ChaCha8Rng,
    checkpoints: &mut Checkpoints<O>,
) -> Result<Layout, Halt> {
    let n = graph.n_vertices;
    let n_components = embedding.ncols();
    assert_eq!(
        embedding.nrows(),
        n,
        "embedding rows must match graph vertices"
    );

    // One `Optimization` segment of `n_epochs` epochs; with no edges there is
    // no work, so the segment is entry-only. A stop at the entry comes before
    // any valid layout, so it is a `Halt`.
    let epochs = if graph.edges.is_empty() { 0 } else { n_epochs };
    checkpoints.enter(Phase::Optimization, Total::Exact(epochs))?;
    if epochs == 0 {
        return Ok(Layout {
            embedding,
            epochs: 0,
            stopped_early: false,
        });
    }

    let max_weight = graph
        .edges
        .iter()
        .map(|&(_, _, w)| w)
        .fold(0.0_f64, f64::max);

    let epochs_per_sample: Vec<f64> = graph
        .edges
        .iter()
        .map(|&(_, _, w)| {
            if w > 0.0 {
                (max_weight / w).max(1.0)
            } else {
                n_epochs as f64 + 1.0
            }
        })
        .collect();

    let mut epoch_of_next_sample: Vec<f64> = epochs_per_sample.clone();
    let clip_val = 4.0;

    for epoch in 0..n_epochs {
        let alpha = initial_alpha * (1.0 - epoch as f64 / n_epochs as f64);

        for (edge_idx, &(i, j, _)) in graph.edges.iter().enumerate() {
            if epoch_of_next_sample[edge_idx] > epoch as f64 {
                continue;
            }
            epoch_of_next_sample[edge_idx] += epochs_per_sample[edge_idx];

            let dist_sq: f64 = (0..n_components)
                .map(|d| (embedding[[i, d]] - embedding[[j, d]]).powi(2))
                .sum();
            let dist_sq = dist_sq.max(1e-10);

            let grad_coeff = -2.0 * a * b * dist_sq.powf(b - 1.0) / (1.0 + a * dist_sq.powf(b));

            for d in 0..n_components {
                let diff = embedding[[i, d]] - embedding[[j, d]];
                let grad = (grad_coeff * diff).clamp(-clip_val, clip_val);
                embedding[[i, d]] += alpha * grad;
                embedding[[j, d]] -= alpha * grad;
            }

            for _ in 0..negative_sample_rate {
                let k = rng.random_range(0..n);
                if k == i {
                    continue;
                }
                let dist_sq: f64 = (0..n_components)
                    .map(|d| (embedding[[i, d]] - embedding[[k, d]]).powi(2))
                    .sum();
                let dist_sq = dist_sq.max(1e-10);

                let grad_coeff = 2.0 * b / ((0.001 + dist_sq) * (1.0 + a * dist_sq.powf(b)));

                for d in 0..n_components {
                    let diff = embedding[[i, d]] - embedding[[k, d]];
                    let grad = (grad_coeff * diff).clamp(-clip_val, clip_val);
                    embedding[[i, d]] += alpha * grad;
                }
            }
        }
        // A stop after a completed epoch keeps its layout; the learning-rate
        // schedule above kept the full `n_epochs`.
        if checkpoints.step().is_err() {
            return Ok(Layout {
                embedding,
                epochs: epoch + 1,
                stopped_early: true,
            });
        }
    }

    Ok(Layout {
        embedding,
        epochs: n_epochs,
        stopped_early: false,
    })
}

/// The optimised layout and how far the epochs went.
#[derive(Debug)]
pub(crate) struct Layout {
    pub(crate) embedding: Array2<f64>,
    /// Epochs run: `n_epochs`, fewer if stopped, 0 with no edges.
    pub(crate) epochs: usize,
    pub(crate) stopped_early: bool,
}

/// Compute the a, b curve parameters from min_dist and spread.
///
/// Fits 1/(1 + a*d^(2b)) to the piecewise target via grid search + refinement.
pub(crate) fn find_ab_params(spread: f64, min_dist: f64) -> (f64, f64) {
    let xs: Vec<f64> = (0..300)
        .map(|i| f64::from(i) * 3.0 * spread / 300.0)
        .collect();
    let ys: Vec<f64> = xs
        .iter()
        .map(|&x| {
            if x <= min_dist {
                1.0
            } else {
                (-(x - min_dist) / spread).exp()
            }
        })
        .collect();

    let loss = |a: f64, b: f64| -> f64 {
        xs.iter()
            .zip(ys.iter())
            .map(|(&x, &y)| {
                let pred = 1.0 / (1.0 + a * x.powf(2.0 * b));
                (pred - y).powi(2)
            })
            .sum::<f64>()
    };

    let mut best_a = 1.0;
    let mut best_b = 1.0;
    let mut best_loss = f64::MAX;

    for ai in 0..50 {
        for bi in 0..50 {
            let a = 0.01 + f64::from(ai) * 0.2;
            let b = 0.01 + f64::from(bi) * 0.1;
            let l = loss(a, b);
            if l < best_loss {
                best_loss = l;
                best_a = a;
                best_b = b;
            }
        }
    }

    for _ in 0..200 {
        let step_a = best_a * 0.01;
        let step_b = best_b * 0.01;
        for &da in &[-step_a, 0.0, step_a] {
            for &db in &[-step_b, 0.0, step_b] {
                let a = (best_a + da).max(1e-6);
                let b = (best_b + db).max(1e-6);
                let l = loss(a, b);
                if l < best_loss {
                    best_loss = l;
                    best_a = a;
                    best_b = b;
                }
            }
        }
    }

    (best_a, best_b)
}
