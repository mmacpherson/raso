use ndarray::{Array2, ArrayView2};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::distance::{DistanceMetric, pairwise_distances_observed};
use crate::progress::{
    Checkpoints, Halt, Observe, Phase, Silent, Total, in_row_blocks, row_blocks,
};

/// The per-point bandwidth search stops once the conditional distribution's
/// entropy is within this distance (in nats) of `ln(perplexity)`.
const ENTROPY_TOLERANCE: f64 = 1e-8;

/// Iteration cap for the bandwidth search. Each row's distances are divided
/// by its largest distance, so a far outlier forces a very large precision;
/// the search doubles beta from 1 and then bisects, so reaching beta = 2^k at
/// the tolerance takes about k + 35 steps. 200 covers outlier-to-inlier
/// distance ratios up to about 1e25. Rows whose target entropy is
/// unattainable (more exact duplicates than the perplexity) stop here.
const MAX_SEARCH_STEPS: usize = 200;

/// Compute the symmetrized joint probability matrix `P` for t-SNE.
///
/// For each sample `i`, finds Gaussian precision `beta_i = 1 / (2 * sigma_i^2)`
/// via binary search so the conditional distribution `p_{j|i}` has Shannon
/// entropy within 1e-8 nats of `ln(perplexity)`, then symmetrizes `P_{ij} = (p_{j|i} + p_{i|j}) / (2n)`.
pub fn joint_probabilities(
    data: ArrayView2<'_, f64>,
    perplexity: f64,
    metric: DistanceMetric,
) -> Array2<f64> {
    match joint_probabilities_observed(data, perplexity, metric, &mut Checkpoints::new(Silent)) {
        Ok(p) => p,
        Err(Halt) => unreachable!("no observer, no stop"),
    }
}

/// [`joint_probabilities`], reporting a `Neighbors` segment (the distances)
/// and an `Affinities` segment (the bandwidth search), each in blocks of rows.
pub(crate) fn joint_probabilities_observed<O: Observe>(
    data: ArrayView2<'_, f64>,
    perplexity: f64,
    metric: DistanceMetric,
    checkpoints: &mut Checkpoints<O>,
) -> Result<Array2<f64>, Halt> {
    let n = data.nrows();
    if n <= 1 {
        return Ok(Array2::zeros((n, n)));
    }

    let dists = pairwise_distances_observed(data, metric, checkpoints)?;
    let target_entropy = perplexity.ln();

    let compute_cond_row = |i: usize| -> Vec<f64> {
        // Normalize row distances by max non-self distance before squaring:
        // keeps squared distances in [0, 1] (no overflow on 1e155 inputs) and
        // makes the beta binary search completely invariant to input units.
        let max_d = (0..n)
            .filter(|&j| j != i)
            .map(|j| dists[[i, j]])
            .fold(0.0f64, f64::max);
        if max_d == 0.0 || !max_d.is_finite() {
            let mut row = vec![1.0 / (n - 1) as f64; n];
            row[i] = 0.0;
            return row;
        }

        let mut sq_dists: Vec<f64> = Vec::with_capacity(n);
        for j in 0..n {
            let d = dists[[i, j]] / max_d;
            sq_dists.push(d * d);
        }

        let mut beta = 1.0_f64;
        let mut beta_min = 0.0_f64;
        let mut beta_max = f64::INFINITY;
        let mut probs = vec![0.0; n];

        for _ in 0..MAX_SEARCH_STEPS {
            // Shift by min non-self squared distance for numerical stability
            let min_sq = sq_dists
                .iter()
                .enumerate()
                .filter(|&(j, _)| j != i)
                .map(|(_, &v)| v)
                .fold(f64::INFINITY, f64::min);

            let mut sum_p = 0.0;
            for j in 0..n {
                if j == i {
                    probs[j] = 0.0;
                } else {
                    let v = (-beta * (sq_dists[j] - min_sq)).exp();
                    probs[j] = v;
                    sum_p += v;
                }
            }

            if sum_p == 0.0 || !sum_p.is_finite() {
                // Beta too large; back off
                beta_max = beta;
                beta = 0.5 * (beta_min + beta_max);
                continue;
            }

            let mut entropy = 0.0;
            for (j, slot) in probs.iter_mut().enumerate() {
                if j != i {
                    *slot /= sum_p;
                    if *slot > 1e-30 {
                        entropy -= *slot * slot.ln();
                    }
                }
            }

            let diff = entropy - target_entropy;
            if diff.abs() < ENTROPY_TOLERANCE {
                break;
            }
            if diff > 0.0 {
                // Entropy too high -> distribution too flat -> increase beta
                beta_min = beta;
                if beta_max.is_infinite() {
                    beta *= 2.0;
                } else {
                    beta = 0.5 * (beta_min + beta_max);
                }
            } else {
                // Entropy too low -> distribution too peaked -> decrease beta
                beta_max = beta;
                beta = 0.5 * (beta_min + beta_max);
            }
        }

        // Normalize row once more in case loop exited early
        let sum: f64 = probs.iter().sum();
        if sum > 0.0 {
            for p in &mut probs {
                *p /= sum;
            }
        } else {
            for (j, p) in probs.iter_mut().enumerate() {
                *p = if j == i { 0.0 } else { 1.0 / (n - 1) as f64 };
            }
        }
        probs
    };

    checkpoints.enter(Phase::Affinities, Total::Exact(row_blocks(n)))?;
    let mut cond_rows: Vec<Vec<f64>> = Vec::with_capacity(n);
    in_row_blocks(checkpoints, n, |rows| {
        #[cfg(feature = "parallel")]
        cond_rows.par_extend(rows.into_par_iter().map(compute_cond_row));
        #[cfg(not(feature = "parallel"))]
        cond_rows.extend(rows.map(compute_cond_row));
    })?;

    let mut p = Array2::zeros((n, n));
    let denom = 2.0 * n as f64;
    let mut total = 0.0;
    for i in 0..n {
        for j in (i + 1)..n {
            let val = ((cond_rows[i][j] + cond_rows[j][i]) / denom).max(1e-12);
            p[[i, j]] = val;
            p[[j, i]] = val;
            total += 2.0 * val;
        }
    }
    if total > 0.0 {
        p /= total;
    }
    Ok(p)
}
