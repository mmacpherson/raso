//! Initial embedding for the layout optimisation, following umap-learn 0.6.0's
//! legacy pipeline (`simplicial_set_embedding`, umap_.py:1613 on).

use ndarray::{Array2, ArrayView2};
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;

use super::distance::DistanceMetric;
use super::graph::FuzzyGraph;
use super::spectral::{Csr, spectral_layout_observed, uniform};
use crate::progress::{Checkpoints, Halt, Observe};

/// How the low-dimensional embedding is initialised before optimisation.
///
/// Both follow umap-learn's legacy (0.5.x / `compatibility_layout=True`)
/// pipeline, and both are finally min-max rescaled to `[0, 10]` per axis
/// before optimisation, as umap-learn does for every init.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum UmapInit {
    /// Eigenvectors of the normalized Laplacian of the (pruned) fuzzy graph,
    /// scaled to max |coordinate| 10 plus N(0, 1e-4) noise. Disconnected graphs
    /// get umap-learn's multi-component layout. umap-learn's default.
    ///
    /// Falls back to uniform random coordinates, as umap-learn does (with a
    /// warning), where an eigensolver fails or does not converge: for the
    /// whole graph, for one component of a disconnected graph that is large
    /// enough to need one (only that component's part of the layout), or for
    /// the embedding of component centroids. It also does so when the whole
    /// graph has fewer than `n_components + 1` vertices.
    /// [`UmapModel::init_used`](super::UmapModel::init_used) reports `Random` in exactly
    /// these cases.
    ///
    /// Separately, a disconnected graph's components smaller than
    /// `2 * n_components` vertices (or at most `n_components + 1`) are always
    /// placed uniformly at random within their region around the component's
    /// centre, as umap-learn's multi-component layout does. That is the
    /// designed layout for such components, not a fallback, and leaves
    /// `init_used` at `Spectral`.
    #[default]
    Spectral,
    /// Uniform on `[-10, 10]` per coordinate.
    Random,
}

/// Standard normal by Box-Muller.
fn standard_normal(rng: &mut ChaCha8Rng) -> f64 {
    let u1: f64 = 1.0 - rng.random::<f64>();
    let u2: f64 = rng.random();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// `noisy_scale_coords` (umap_.py:1429-1434).
pub(super) fn noisy_scale_coords(
    coords: &mut Array2<f64>,
    rng: &mut ChaCha8Rng,
    max_coord: f64,
    noise: f64,
) {
    let max_abs = coords.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
    let expansion = if max_abs > 0.0 {
        max_coord / max_abs
    } else {
        0.0
    };
    for v in coords.iter_mut() {
        *v = *v * expansion + noise * standard_normal(rng);
    }
}

/// Per-column min-max to `[0, 10]` (umap_.py:1994-1999). A constant column
/// (where umap-learn would divide by zero) is set to 0.
pub(super) fn rescale_to_box(embedding: &mut Array2<f64>) {
    for mut col in embedding.columns_mut() {
        let min = col.iter().copied().fold(f64::INFINITY, f64::min);
        let max = col.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let range = max - min;
        if range > 0.0 && range.is_finite() {
            col.mapv_inplace(|v| 10.0 * (v - min) / range);
        } else {
            col.fill(0.0);
        }
    }
}

/// The legacy pruning threshold (umap_.py:1853-1858): edges below
/// `max_w / n_epochs` (or `/ default_epochs` when `n_epochs <= 10`) are dropped
/// before initialisation. The optimiser never samples them either.
fn prune_threshold(graph: &FuzzyGraph, n_epochs: usize, default_epochs: usize) -> f64 {
    let max_w = graph
        .edges
        .iter()
        .map(|&(_, _, w)| w)
        .fold(0.0_f64, f64::max);
    let divisor = if n_epochs > 10 {
        n_epochs
    } else {
        default_epochs
    };
    max_w / divisor as f64
}

/// Build the initial embedding, drawing all randomness from `rng`. Also
/// returns the initialisation actually used: `Random` if a spectral layout
/// fell back to random coordinates anywhere.
#[allow(
    clippy::too_many_arguments,
    reason = "the UMAP initialisation parameters, passed through unchanged"
)]
pub(crate) fn initial_embedding<O: Observe>(
    init: UmapInit,
    data: ArrayView2<'_, f64>,
    metric: DistanceMetric,
    graph: &FuzzyGraph,
    n_components: usize,
    n_epochs: usize,
    default_epochs: usize,
    rng: &mut ChaCha8Rng,
    checkpoints: &mut Checkpoints<O>,
) -> Result<(Array2<f64>, UmapInit), Halt> {
    let n = graph.n_vertices;
    let (mut embedding, used) = match init {
        UmapInit::Random => (
            Array2::from_shape_simple_fn((n, n_components), || uniform(rng, -10.0, 10.0)),
            UmapInit::Random,
        ),
        UmapInit::Spectral => {
            let csr = Csr::from_graph(graph, prune_threshold(graph, n_epochs, default_epochs));
            let mut fell_back = false;
            // A stop propagates: it is never reported as a random start.
            let mut emb = spectral_layout_observed(
                Some((data, metric)),
                &csr,
                n_components,
                rng,
                &mut fell_back,
                checkpoints,
            )?;
            noisy_scale_coords(&mut emb, rng, 10.0, 0.0001);
            let used = if fell_back {
                UmapInit::Random
            } else {
                UmapInit::Spectral
            };
            (emb, used)
        }
    };
    rescale_to_box(&mut embedding);
    Ok((embedding, used))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn rescale_maps_each_column_to_0_10() {
        let mut e = array![[-1.0, 5.0], [3.0, 5.0], [1.0, 5.0]];
        rescale_to_box(&mut e);
        assert_eq!(e, array![[0.0, 0.0], [10.0, 0.0], [5.0, 0.0]]);
    }

    #[test]
    fn noisy_scale_sets_max_abs_to_ten() {
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let mut e = array![[0.5, -2.0], [1.0, 0.25]];
        noisy_scale_coords(&mut e, &mut rng, 10.0, 0.0);
        assert_eq!(e, array![[2.5, -10.0], [5.0, 1.25]]);
    }
}
