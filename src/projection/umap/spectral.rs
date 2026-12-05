//! Spectral initialisation of the fuzzy graph, following umap-learn 0.6.0's
//! legacy (`compatibility_layout=True`) pipeline in `umap/spectral.py`.
//!
//! The embedding is the eigenvectors of the normalized Laplacian
//! `L = I - D^-1/2 W D^-1/2` for the `dim` smallest nontrivial eigenvalues.
//! umap-learn computes the `dim + 1` smallest with ARPACK (`eigsh`, `which="SM"`)
//! and drops the first; here the trivial eigenvector (`sqrt(degree)`, exact for a
//! connected graph) is deflated and a restarted block Krylov method on the
//! sparse graph ([`block_largest`]) finds the next `dim`. Small graphs use the
//! dense Jacobi solver.

use ndarray::{Array2, ArrayView2};
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;

use super::distance::{DistanceMetric, euclidean, metric_distance};
use super::graph::FuzzyGraph;
use crate::linalg::{NoConvergence, symmetric_eigen, symmetric_eigen_observed};
#[cfg(test)]
use crate::progress::Silent;
use crate::progress::{Checkpoints, Halt, Inner, Observe, Phase, Total};

/// Graphs (and component-centroid affinities) with at most this many vertices
/// are solved densely with Jacobi; above it the sparse block solver is used.
/// Cyclic Jacobi is O(n^3) per sweep: on a 15-NN fuzzy graph (release build)
/// it took 0.3 s at n = 200, 28 s at n = 500 and 149 s at n = 1000. The block
/// solver takes about 1.7 s at n = 10 000 on a 15-NN swiss roll, and 1000
/// component centroids take under a second.
const DENSE_LIMIT: usize = 100;

/// Krylov basis size bounds for the sparse solver. umap-learn passes
/// `ncv = max(2k + 1, sqrt(n))` to ARPACK; the block method needs a few block
/// steps per restart, hence the floor, and the cap bounds the O(n * m^2)
/// reorthogonalisation and O(m^3) Rayleigh-Ritz per restart.
const MIN_BASIS: usize = 32;
const MAX_BASIS: usize = 64;

/// Bound for adaptive basis growth: when the wanted residuals stop shrinking
/// (clustered small eigenvalues, e.g. clusters joined by a few weak edges),
/// the basis doubles up to this size.
const MAX_GROWN_BASIS: usize = 256;

/// Restarts without the worst wanted residual halving before the basis grows.
/// Long enough to clear the initial plateau of an ordinary solve (about 10
/// restarts on a 15-NN swiss roll) before steady convergence.
const STALL_RESTARTS: usize = 16;

/// Compressed sparse row adjacency, symmetric, no self loops expected.
#[derive(Debug, Clone)]
pub(crate) struct Csr {
    pub(crate) n: usize,
    indptr: Vec<usize>,
    indices: Vec<usize>,
    data: Vec<f64>,
}

impl Csr {
    /// Build from `graph`, dropping edges with weight below `threshold`
    /// (umap-learn prunes `w < max_w / n_epochs` before initialising,
    /// umap_.py:1853-1858).
    pub(crate) fn from_graph(graph: &FuzzyGraph, threshold: f64) -> Self {
        let n = graph.n_vertices;
        let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        for &(i, j, w) in &graph.edges {
            if w >= threshold && w > 0.0 {
                rows[i].push((j, w));
            }
        }
        Self::from_rows(rows)
    }

    fn from_rows(mut rows: Vec<Vec<(usize, f64)>>) -> Self {
        let n = rows.len();
        let mut indptr = Vec::with_capacity(n + 1);
        let mut indices = Vec::new();
        let mut data = Vec::new();
        indptr.push(0);
        for row in rows.iter_mut() {
            row.sort_by_key(|&(j, _)| j);
            for &(j, w) in row.iter() {
                indices.push(j);
                data.push(w);
            }
            indptr.push(indices.len());
        }
        Self {
            n,
            indptr,
            indices,
            data,
        }
    }

    fn row(&self, i: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        let range = self.indptr[i]..self.indptr[i + 1];
        self.indices[range.clone()]
            .iter()
            .copied()
            .zip(self.data[range].iter().copied())
    }

    /// Induced subgraph on `members` (sorted global indices).
    fn subgraph(&self, members: &[usize]) -> Self {
        let mut local = vec![usize::MAX; self.n];
        for (li, &g) in members.iter().enumerate() {
            local[g] = li;
        }
        let rows = members
            .iter()
            .map(|&g| {
                self.row(g)
                    .filter(|&(j, _)| local[j] != usize::MAX)
                    .map(|(j, w)| (local[j], w))
                    .collect()
            })
            .collect();
        Self::from_rows(rows)
    }

    /// Weighted degree (column sums equal row sums for a symmetric graph).
    fn degrees(&self) -> Vec<f64> {
        (0..self.n)
            .map(|i| self.row(i).map(|(_, w)| w).sum())
            .collect()
    }
}

/// Connected components, labelled in order of each component's lowest vertex
/// (the order `scipy.sparse.csgraph.connected_components` produces).
pub(crate) fn connected_components(graph: &Csr) -> (usize, Vec<usize>) {
    let mut labels = vec![usize::MAX; graph.n];
    let mut count = 0;
    let mut stack = Vec::new();
    for start in 0..graph.n {
        if labels[start] != usize::MAX {
            continue;
        }
        labels[start] = count;
        stack.push(start);
        while let Some(v) = stack.pop() {
            for (u, _) in graph.row(v) {
                if labels[u] == usize::MAX {
                    labels[u] = count;
                    stack.push(u);
                }
            }
        }
        count += 1;
    }
    (count, labels)
}

pub(crate) fn uniform(rng: &mut ChaCha8Rng, low: f64, high: f64) -> f64 {
    low + (high - low) * rng.random::<f64>()
}

/// `spectral_layout` (spectral.py:352, via `_spectral_layout` at 539).
///
/// `data` and `metric` are used only to place disconnected components.
/// `fell_back` is set when any part of the layout had to use uniform random
/// coordinates because an eigensolver failed or the graph was too small for
/// `dim` eigenvectors (umap-learn warns and does the same, spectral.py:720).
#[cfg(test)]
pub(crate) fn spectral_layout(
    data: Option<(ArrayView2<'_, f64>, DistanceMetric)>,
    graph: &Csr,
    dim: usize,
    rng: &mut ChaCha8Rng,
    fell_back: &mut bool,
) -> Array2<f64> {
    silent(spectral_layout_observed(
        data,
        graph,
        dim,
        rng,
        fell_back,
        &mut Checkpoints::new(Silent),
    ))
}

/// An unobserved computation cannot have been stopped.
#[cfg(test)]
fn silent<T>(result: Result<T, Halt>) -> T {
    match result {
        Ok(value) => value,
        Err(Halt) => unreachable!("no observer, no stop"),
    }
}

/// Eigenvalues with their eigenvectors as columns.
type Eigenpairs = (Vec<f64>, Array2<f64>);

/// A Jacobi solve as this module's `Option` (no convergence is `None`), with
/// a stop kept apart as `Err(Halt)`: a stop never becomes a fallback.
fn solved<T>(result: Result<T, Inner<NoConvergence>>) -> Result<Option<T>, Halt> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(Inner::Failed(NoConvergence)) => Ok(None),
        Err(Inner::Halt) => Err(Halt),
    }
}

/// [`spectral_layout`] with progress: each eigensolver reports its own
/// `Eigensolver` segments. A stop is `Err(Halt)`, never a random fallback.
pub(crate) fn spectral_layout_observed<O: Observe>(
    data: Option<(ArrayView2<'_, f64>, DistanceMetric)>,
    graph: &Csr,
    dim: usize,
    rng: &mut ChaCha8Rng,
    fell_back: &mut bool,
    checkpoints: &mut Checkpoints<O>,
) -> Result<Array2<f64>, Halt> {
    let (n_components, labels) = connected_components(graph);
    if n_components > 1 {
        return multi_component_layout(
            data,
            graph,
            n_components,
            &labels,
            dim,
            rng,
            fell_back,
            checkpoints,
        );
    }
    let n = graph.n;
    let k = dim + 1;
    // spectral.py:651-656 and the solver-failure fallback at 720-727.
    let random_fallback =
        |rng: &mut ChaCha8Rng| Array2::from_shape_simple_fn((n, dim), || uniform(rng, -10.0, 10.0));
    if n < k {
        *fell_back = true;
        return Ok(random_fallback(rng));
    }
    let solution = if n <= DENSE_LIMIT.max(k) {
        dense_smallest_nontrivial_observed(graph, dim, checkpoints)?
    } else {
        lanczos_smallest_nontrivial_observed(graph, dim, checkpoints)?
    };
    Ok(match solution {
        Some((_, vectors)) => vectors,
        None => {
            *fell_back = true;
            random_fallback(rng)
        }
    })
}

/// Normalized Laplacian eigenvectors `order[1:k]` by the dense Jacobi solver
/// (mirrors spectral.py:669-672 and 716).
#[cfg(test)]
fn dense_smallest_nontrivial(graph: &Csr, dim: usize) -> Option<(Vec<f64>, Array2<f64>)> {
    silent(dense_smallest_nontrivial_observed(
        graph,
        dim,
        &mut Checkpoints::new(Silent),
    ))
}

fn dense_smallest_nontrivial_observed<O: Observe>(
    graph: &Csr,
    dim: usize,
    checkpoints: &mut Checkpoints<O>,
) -> Result<Option<Eigenpairs>, Halt> {
    let n = graph.n;
    let Some(inv_sqrt) = inv_sqrt_degrees(graph) else {
        return Ok(None);
    };
    let mut lap = Array2::<f64>::eye(n);
    for i in 0..n {
        for (j, w) in graph.row(i) {
            lap[[i, j]] -= inv_sqrt[i] * w * inv_sqrt[j];
        }
    }
    let Some((values, vectors)) = solved(symmetric_eigen_observed(lap, checkpoints))? else {
        return Ok(None);
    };
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
    Ok(Some((
        (0..dim).map(|c| values[order[c + 1]]).collect(),
        Array2::from_shape_fn((n, dim), |(r, c)| vectors[[r, order[c + 1]]]),
    )))
}

fn inv_sqrt_degrees(graph: &Csr) -> Option<Vec<f64>> {
    let deg = graph.degrees();
    if deg.iter().any(|&d| d <= 0.0 || !d.is_finite()) {
        return None;
    }
    Some(deg.iter().map(|d| 1.0 / d.sqrt()).collect())
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn axpy(alpha: f64, x: &[f64], y: &mut [f64]) {
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi += alpha * xi;
    }
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// Smallest nontrivial eigenvectors of the normalized Laplacian of a connected
/// graph, by [`block_largest`] on `A = D^-1/2 W D^-1/2` with the trivial
/// eigenvector `sqrt(d)` deflated. Returns the Laplacian eigenvalues
/// (ascending) with the eigenvectors as columns.
#[cfg(test)]
fn lanczos_smallest_nontrivial(graph: &Csr, dim: usize) -> Option<(Vec<f64>, Array2<f64>)> {
    silent(lanczos_smallest_nontrivial_observed(
        graph,
        dim,
        &mut Checkpoints::new(Silent),
    ))
}

fn lanczos_smallest_nontrivial_observed<O: Observe>(
    graph: &Csr,
    dim: usize,
    checkpoints: &mut Checkpoints<O>,
) -> Result<Option<Eigenpairs>, Halt> {
    let n = graph.n;
    let Some(inv_sqrt) = inv_sqrt_degrees(graph) else {
        return Ok(None);
    };
    let trivial: Vec<f64> = inv_sqrt.iter().map(|s| 1.0 / s).collect();
    let apply = |x: &[f64], y: &mut [f64]| {
        for (i, yi) in y.iter_mut().enumerate() {
            let s: f64 = graph.row(i).map(|(j, w)| w * inv_sqrt[j] * x[j]).sum();
            *yi = inv_sqrt[i] * s;
        }
    };
    // umap-learn starts ARPACK from all ones (spectral.py:683); it is the
    // first vector of the starting block.
    let Some((theta, vectors)) = block_largest(
        n,
        &apply,
        Some(&trivial),
        dim,
        Some(vec![1.0; n]),
        checkpoints,
    )?
    else {
        return Ok(None);
    };
    Ok(Some((theta.iter().map(|t| 1.0 - t).collect(), vectors)))
}

/// Largest `count` eigenpairs of the symmetric operator `apply` on `R^n`,
/// restricted to the complement of `deflate` when given. Eigenvalues are
/// returned in descending order with unit eigenvectors as columns.
///
/// Restarted block Krylov method with explicit Rayleigh-Ritz:
///
/// - The starting block has `count + 2` vectors: `start` (if given) and
///   seeded uniform random vectors, orthonormalised. A scalar Krylov space
///   holds one direction of each eigenspace its start touches, so it misses
///   the second member of a repeated eigenvalue, and on symmetric graphs a
///   structured start such as all ones can be exactly orthogonal to a wanted
///   mode. A block of random vectors has, with probability one, a component
///   in every eigenvector and spans up to `count + 2` directions of any
///   repeated eigenspace.
/// - The basis grows block by block from `A` times the newest block, with two
///   passes of full Gram-Schmidt against the deflated vector and the basis. A
///   direction lost to cancellation is replaced by a fresh seeded random one.
/// - Each cycle forms `H = V' A V` from stored products (not from recurrence
///   coefficients), takes Ritz pairs, and checks the wanted ones by their
///   explicit residual `|A x - theta x|` against ARPACK's rule for the
///   Laplacian `L = I - A`: `tol * max(eps^(2/3), |1 - theta|)` with
///   `tol = 1e-4` (spectral.py:682), or the rounding floor
///   `64 sqrt(n) eps` if larger, since `|A| <= 1`.
/// - Otherwise it restarts from the leading Ritz vectors (thick restart) and
///   expands from `A` times the leading block, i.e. from their residuals.
/// - When the basis spans the whole (deflated) space, Rayleigh-Ritz is exact
///   and the wanted pairs are returned without a residual test. If expansion
///   finds no new direction before that, the pairs must still pass the
///   residual test, or the solver gives up (`None`).
///
/// The basis starts at `clamp(max(2 count + 1, sqrt n), 32, 64)` vectors (at
/// least three blocks). If the worst wanted residual, relative to its
/// threshold, has not halved in 16 restarts, the basis doubles, up to 256
/// vectors: clustered small eigenvalues (clusters joined by a few weak edges)
/// converge too slowly in a small Krylov space, while the common case keeps
/// the small one.
///
/// Gives up (`None`) after `5 n` restarts, ARPACK's `maxiter` (spectral.py:684).
/// Deterministic: the random vectors come from a fixed seed.
///
/// Reports one `Eigensolver` segment whose units are restart cycles, at most
/// `5 n`. A stop is `Err(Halt)`, kept apart from giving up (`Ok(None)`). The
/// small Rayleigh-Ritz solves inside are not observed: they are cheap, and a
/// segment of their own would interleave with this one.
fn block_largest<O: Observe>(
    n: usize,
    apply: &dyn Fn(&[f64], &mut [f64]),
    deflate: Option<&[f64]>,
    count: usize,
    start: Option<Vec<f64>>,
    checkpoints: &mut Checkpoints<O>,
) -> Result<Option<Eigenpairs>, Halt> {
    let deflate: Option<Vec<f64>> = deflate.map(|t| {
        let tn = norm(t);
        t.iter().map(|v| v / tn).collect()
    });
    let available = n - usize::from(deflate.is_some());
    if count == 0 || count > available {
        return Ok(None);
    }
    let block = (count + 2).min(available);
    let mut m = (2 * (count + 1) + 1)
        .max(n.isqrt())
        .clamp(MIN_BASIS, MAX_BASIS)
        .max(3 * block)
        .min(available);
    let keep_for = |m: usize| {
        (count + (m - count) / 2)
            .min(m.saturating_sub(block))
            .max(count)
    };
    let mut keep = keep_for(m);
    let grown_limit = MAX_GROWN_BASIS.max(m).min(available);
    // Progress tracking for growth: the worst wanted residual relative to its
    // acceptance threshold, at the last checkpoint.
    let mut checkpoint = f64::INFINITY;
    let mut since_progress = 0;
    let tol = 1e-4;
    let eps23 = (f64::EPSILON / 2.0).powf(2.0 / 3.0);
    let max_restarts = 5 * n;
    // Rounding floor of the explicit residual (|A| <= 1 for a normalized
    // adjacency): without it an exactly zero Laplacian eigenvalue, as on a
    // disconnected graph, would need a residual below 1e-4 * eps^(2/3).
    let floor = 64.0 * (n as f64).sqrt() * f64::EPSILON;
    let mut rng = ChaCha8Rng::seed_from_u64(0x5eed_1a2c);

    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(m);
    let mut images: Vec<Vec<f64>> = Vec::with_capacity(m);
    // Orthonormalise `v` against the deflated vector and the basis (two
    // passes); push it with its image if it keeps a meaningful norm, else
    // try fresh random directions. Returns false when the space is exhausted.
    let push = |mut v: Vec<f64>,
                basis: &mut Vec<Vec<f64>>,
                images: &mut Vec<Vec<f64>>,
                rng: &mut ChaCha8Rng|
     -> bool {
        #[cfg(test)]
        if test_hooks::push_refused() {
            return false;
        }
        for attempt in 0..9 {
            if basis.len() >= available {
                return false;
            }
            if attempt > 0 {
                v = (0..n).map(|_| uniform(rng, -1.0, 1.0)).collect();
            }
            let before = norm(&v);
            if before > 0.0 && before.is_finite() {
                for _ in 0..2 {
                    if let Some(t) = &deflate {
                        let c = dot(t, &v);
                        axpy(-c, t, &mut v);
                    }
                    for b in basis.iter() {
                        let c = dot(b, &v);
                        axpy(-c, b, &mut v);
                    }
                }
                let after = norm(&v);
                // Two Gram-Schmidt passes leave the result orthogonal to
                // working precision unless nearly all of it cancelled.
                if after > 1e-12 * before {
                    v.iter_mut().for_each(|x| *x /= after);
                    let mut av = vec![0.0; n];
                    apply(&v, &mut av);
                    basis.push(v);
                    images.push(av);
                    return true;
                }
            }
        }
        false
    };

    // Projected matrix H = V' A V, extended by one row and column per pushed
    // vector and replaced by the diagonal of Ritz values at a restart.
    let mut h = Array2::<f64>::zeros((m, m));
    let extend = |h: &mut Array2<f64>, basis: &[Vec<f64>], images: &[Vec<f64>]| {
        let k = basis.len() - 1;
        for i in 0..=k {
            let v = dot(&basis[i], &images[k]);
            h[[i, k]] = v;
            h[[k, i]] = v;
        }
    };
    // The segment opens before the first product, so a stop at its entry
    // does no work.
    checkpoints.enter(Phase::Eigensolver, Total::AtMost(max_restarts))?;
    let mut frontier: Vec<usize> = Vec::with_capacity(block);
    let mut first = start.into_iter();
    for _ in 0..block {
        let v = first
            .next()
            .unwrap_or_else(|| (0..n).map(|_| uniform(&mut rng, -1.0, 1.0)).collect());
        if push(v, &mut basis, &mut images, &mut rng) {
            extend(&mut h, &basis, &images);
            frontier.push(basis.len() - 1);
        }
    }

    for _ in 0..max_restarts {
        // Expand block by block until the basis holds m vectors. `stalled`
        // records an expansion that found no new direction before the basis
        // spanned the space; it is not evidence of convergence.
        let mut stalled = false;
        while basis.len() < m && basis.len() < available && !stalled {
            let mut next = Vec::with_capacity(frontier.len());
            for &f in &frontier {
                if basis.len() >= m {
                    break;
                }
                let w = images[f].clone();
                if push(w, &mut basis, &mut images, &mut rng) {
                    extend(&mut h, &basis, &images);
                    next.push(basis.len() - 1);
                } else {
                    stalled = true;
                    break;
                }
            }
            if next.is_empty() {
                stalled = true;
            }
            frontier = next;
        }
        let size = basis.len();
        // Only a basis spanning the whole (deflated) space makes
        // Rayleigh-Ritz exact; anything else must pass the residual test.
        let full = size >= available;
        if size < count {
            return Ok(None);
        }

        // Rayleigh-Ritz on the stored products.
        let projected = h.slice(ndarray::s![..size, ..size]).to_owned();
        let Ok((theta, y)) = symmetric_eigen(projected) else {
            return Ok(None);
        };
        let mut order: Vec<usize> = (0..size).collect();
        order.sort_by(|&a, &b| theta[b].total_cmp(&theta[a]));
        let combine = |source: &[Vec<f64>], c: usize| {
            let mut v = vec![0.0; n];
            for (r, b) in source.iter().enumerate() {
                axpy(y[[r, c]], b, &mut v);
            }
            v
        };
        let wanted: Vec<(f64, Vec<f64>, Vec<f64>)> = order[..count]
            .iter()
            .map(|&c| (theta[c], combine(&basis, c), combine(&images, c)))
            .collect();
        // Worst wanted residual relative to its acceptance threshold.
        let worst = wanted
            .iter()
            .map(|(t, x, ax)| {
                let r = ax
                    .iter()
                    .zip(x)
                    .map(|(a, v)| (a - t * v).powi(2))
                    .sum::<f64>()
                    .sqrt();
                let ratio = r / (tol * eps23.max((1.0 - t).abs())).max(floor);
                if ratio.is_finite() {
                    ratio
                } else {
                    f64::INFINITY
                }
            })
            .fold(0.0_f64, f64::max);
        let converged = full || worst <= 1.0;
        if converged {
            let values = wanted.iter().map(|w| w.0).collect();
            let vectors = Array2::from_shape_fn((n, count), |(r, c)| wanted[c].1[r]);
            return Ok(Some((values, vectors)));
        }
        if full || stalled {
            return Ok(None);
        }
        // A restart cycle ended without convergence: one unit.
        checkpoints.step()?;

        // Grow the basis when the residuals have stalled: the fast path keeps
        // its size, and clustered eigenvalues get a wider Krylov space.
        if worst < 0.5 * checkpoint {
            checkpoint = worst;
            since_progress = 0;
        } else {
            since_progress += 1;
            if since_progress >= STALL_RESTARTS && m < grown_limit {
                m = (2 * m).min(grown_limit);
                keep = keep_for(m);
                h = Array2::<f64>::zeros((m, m));
                checkpoint = worst;
                since_progress = 0;
            }
        }

        // Thick restart: keep the leading Ritz vectors, expand from the
        // leading block.
        let kept: Vec<usize> = order[..keep.min(size)].to_vec();
        let new_basis: Vec<Vec<f64>> = kept.iter().map(|&c| combine(&basis, c)).collect();
        let new_images: Vec<Vec<f64>> = kept.iter().map(|&c| combine(&images, c)).collect();
        basis = new_basis;
        images = new_images;
        h.fill(0.0);
        for (i, &c) in kept.iter().enumerate() {
            h[[i, i]] = theta[c];
        }
        frontier = (0..block.min(kept.len())).collect();
    }
    Ok(None)
}

/// `multi_component_layout` (spectral.py:194-349, the `if True:` branch).
#[allow(
    clippy::too_many_arguments,
    reason = "the spectral.py signature plus progress"
)]
fn multi_component_layout<O: Observe>(
    data: Option<(ArrayView2<'_, f64>, DistanceMetric)>,
    graph: &Csr,
    n_components: usize,
    labels: &[usize],
    dim: usize,
    rng: &mut ChaCha8Rng,
    fell_back: &mut bool,
    checkpoints: &mut Checkpoints<O>,
) -> Result<Array2<f64>, Halt> {
    let meta = if n_components > 2 * dim {
        component_layout_observed(data, n_components, labels, dim, rng, fell_back, checkpoints)?
    } else {
        // spectral.py:287-289: +/- unit vectors.
        let k = n_components.div_ceil(2);
        Array2::from_shape_fn((n_components, dim), |(c, d)| {
            let (row, sign) = if c < k { (c, 1.0) } else { (c - k, -1.0) };
            if row == d { sign } else { 0.0 }
        })
    };

    let mut members: Vec<Vec<usize>> = vec![Vec::new(); n_components];
    for (v, &l) in labels.iter().enumerate() {
        members[l].push(v);
    }

    let mut result = Array2::<f64>::zeros((graph.n, dim));
    for (label, verts) in members.iter().enumerate() {
        // spectral.py:296-297: half the distance to the nearest other centre.
        let data_range = (0..n_components)
            .map(|o| euclidean(meta.row(label), meta.row(o)))
            .filter(|&d| d > 0.0)
            .fold(f64::INFINITY, f64::min)
            / 2.0;
        let data_range = if data_range.is_finite() {
            data_range
        } else {
            1.0
        };
        let size = verts.len();
        if size < 2 * dim || size <= dim + 1 {
            for &v in verts {
                for d in 0..dim {
                    result[[v, d]] = uniform(rng, -data_range, data_range) + meta[[label, d]];
                }
            }
        } else {
            let sub = graph.subgraph(verts);
            // A stop in one component ends the whole layout: no later
            // component is laid out, and nothing falls back.
            let emb = spectral_layout_observed(None, &sub, dim, rng, fell_back, checkpoints)?;
            let max_abs = emb.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
            let expansion = if max_abs > 0.0 {
                data_range / max_abs
            } else {
                0.0
            };
            for (li, &v) in verts.iter().enumerate() {
                for d in 0..dim {
                    result[[v, d]] = emb[[li, d]] * expansion + meta[[label, d]];
                }
            }
        }
    }
    Ok(result)
}

/// `component_layout` (spectral.py:20-191): spectral embedding of component
/// centroids with affinity `exp(-d^2)`, as sklearn's `SpectralEmbedding`
/// (`affinity="precomputed"`) computes it, divided by its maximum entry.
#[cfg(test)]
fn component_layout(
    data: Option<(ArrayView2<'_, f64>, DistanceMetric)>,
    n_components: usize,
    labels: &[usize],
    dim: usize,
    rng: &mut ChaCha8Rng,
    fell_back: &mut bool,
) -> Array2<f64> {
    silent(component_layout_observed(
        data,
        n_components,
        labels,
        dim,
        rng,
        fell_back,
        &mut Checkpoints::new(Silent),
    ))
}

fn component_layout_observed<O: Observe>(
    data: Option<(ArrayView2<'_, f64>, DistanceMetric)>,
    n_components: usize,
    labels: &[usize],
    dim: usize,
    rng: &mut ChaCha8Rng,
    fell_back: &mut bool,
    checkpoints: &mut Checkpoints<O>,
) -> Result<Array2<f64>, Halt> {
    let Some((data, metric)) = data else {
        // spectral.py:75-77.
        return Ok(Array2::from_shape_simple_fn((n_components, dim), || {
            rng.random::<f64>() * 10.0
        }));
    };
    let n_features = data.ncols();
    let mut centroids = Array2::<f64>::zeros((n_components, n_features));
    let mut counts = vec![0usize; n_components];
    for (row, &l) in data.rows().into_iter().zip(labels) {
        counts[l] += 1;
        let mut c = centroids.row_mut(l);
        c += &row;
    }
    for (mut c, &cnt) in centroids.rows_mut().into_iter().zip(&counts) {
        c /= cnt as f64;
    }
    let mut affinity = Array2::<f64>::zeros((n_components, n_components));
    for i in 0..n_components {
        for j in 0..n_components {
            let d = metric_distance(metric, centroids.row(i), centroids.row(j));
            affinity[[i, j]] = (-(d * d)).exp();
        }
    }
    let mut emb = match sklearn_spectral_embedding_observed(&affinity, dim, checkpoints)? {
        Some(emb) => emb,
        None => {
            *fell_back = true;
            Array2::from_shape_simple_fn((n_components, dim), || rng.random())
        }
    };
    let max = emb.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if max.is_finite() && max != 0.0 {
        emb /= max;
    }
    Ok(emb)
}

/// sklearn `spectral_embedding(affinity, n_components=dim, drop_first=True,
/// norm_laplacian=True)` on a dense affinity: the diagonal is ignored for the
/// degrees, eigenvectors of the normalized Laplacian are scaled by
/// `D^-1/2`, sign-flipped so each vector's largest-magnitude entry is positive,
/// and the first is dropped.
///
/// Up to [`DENSE_LIMIT`] components the Laplacian is diagonalized densely;
/// above it [`block_largest`] finds the `dim + 1` largest eigenpairs of
/// `I - L` with `O(c^2)` work per product, instead of `O(c^3)` per Jacobi sweep.
#[cfg(test)]
fn sklearn_spectral_embedding(affinity: &Array2<f64>, dim: usize) -> Option<Array2<f64>> {
    silent(sklearn_spectral_embedding_observed(
        affinity,
        dim,
        &mut Checkpoints::new(Silent),
    ))
}

fn sklearn_spectral_embedding_observed<O: Observe>(
    affinity: &Array2<f64>,
    dim: usize,
    checkpoints: &mut Checkpoints<O>,
) -> Result<Option<Array2<f64>>, Halt> {
    let n = affinity.nrows();
    let dd: Vec<f64> = (0..n)
        .map(|i| {
            let deg: f64 = (0..n).filter(|&j| j != i).map(|j| affinity[[i, j]]).sum();
            if deg > 0.0 { deg.sqrt() } else { 1.0 }
        })
        .collect();
    if n <= dim {
        return Ok(None);
    }
    // Columns are the dim + 1 smallest Laplacian eigenvectors, ascending.
    let smallest: Array2<f64> = if n <= DENSE_LIMIT {
        let lap = Array2::from_shape_fn((n, n), |(i, j)| {
            if i == j {
                1.0
            } else {
                -affinity[[i, j]] / (dd[i] * dd[j])
            }
        });
        let Some((values, vectors)) = solved(symmetric_eigen_observed(lap, checkpoints))? else {
            return Ok(None);
        };
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
        Array2::from_shape_fn((n, dim + 1), |(r, c)| vectors[[r, order[c]]])
    } else {
        let apply = |x: &[f64], y: &mut [f64]| {
            for (i, yi) in y.iter_mut().enumerate() {
                let s: f64 = (0..n)
                    .filter(|&j| j != i)
                    .map(|j| affinity[[i, j]] / dd[j] * x[j])
                    .sum();
                *yi = s / dd[i];
            }
        };
        // sqrt(degree) is an exact null vector of L (isolated centroids,
        // whose rows of L are the identity, contribute 0); deflate it and
        // prepend it, as the column sklearn drops.
        let trivial: Vec<f64> = (0..n)
            .map(|i| {
                (0..n)
                    .filter(|&j| j != i)
                    .map(|j| affinity[[i, j]])
                    .sum::<f64>()
                    .sqrt()
            })
            .collect();
        let tn = norm(&trivial);
        if tn == 0.0 || !tn.is_finite() {
            return Ok(None);
        }
        let Some((_, rest)) = block_largest(n, &apply, Some(&trivial), dim, None, checkpoints)?
        else {
            return Ok(None);
        };
        Array2::from_shape_fn((n, dim + 1), |(r, c)| {
            if c == 0 {
                trivial[r] / tn
            } else {
                rest[[r, c - 1]]
            }
        })
    };
    let mut out = Array2::<f64>::zeros((n, dim));
    for c in 0..dim {
        let col = c + 1;
        let scaled: Vec<f64> = (0..n).map(|r| smallest[[r, col]] / dd[r]).collect();
        let mut arg = 0;
        for (r, v) in scaled.iter().enumerate() {
            if v.abs() > scaled[arg].abs() {
                arg = r;
            }
        }
        let sign = if scaled[arg] < 0.0 { -1.0 } else { 1.0 };
        for (r, v) in scaled.iter().enumerate() {
            out[[r, c]] = sign * v;
        }
    }
    Ok(Some(out))
}

/// Test-only fault injection for the block solver.
#[cfg(test)]
mod test_hooks {
    use std::cell::Cell;

    thread_local! {
        /// Pushes still allowed before `push` refuses every vector.
        static PUSH_BUDGET: Cell<Option<usize>> = const { Cell::new(None) };
    }

    pub(super) fn refuse_pushes_after(count: Option<usize>) {
        PUSH_BUDGET.with(|b| b.set(count));
    }

    pub(super) fn push_refused() -> bool {
        PUSH_BUDGET.with(|b| match b.get() {
            Some(0) => true,
            Some(k) => {
                b.set(Some(k - 1));
                false
            }
            None => false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ring(n: usize) -> Csr {
        let rows = (0..n)
            .map(|i| vec![((i + n - 1) % n, 1.0), ((i + 1) % n, 1.0)])
            .collect();
        Csr::from_rows(rows)
    }

    /// Symmetric graph from an undirected weighted edge list.
    fn weighted(n: usize, edges: &[(usize, usize, f64)]) -> Csr {
        let mut rows = vec![Vec::new(); n];
        for &(i, j, w) in edges {
            rows[i].push((j, w));
            rows[j].push((i, w));
        }
        Csr::from_rows(rows)
    }

    /// Two identical chains with irregular weights, joined vertex to vertex
    /// by weak links (Codex's PR #19 case): the weak-link separation mode is
    /// orthogonal to the all-ones start by symmetry.
    fn twin_chains(len: usize) -> Csr {
        let mut edges = Vec::new();
        for i in 0..len - 1 {
            let w = 1.0 + ((17 * i) % 31) as f64 / 31.0;
            edges.push((i, i + 1, w));
            edges.push((len + i, len + i + 1, w));
        }
        for i in 0..len {
            edges.push((i, len + i, 1e-5));
        }
        weighted(2 * len, &edges)
    }

    /// Laplacian `L = I - D^-1/2 W D^-1/2` as a dense matrix.
    fn dense_laplacian(graph: &Csr) -> Array2<f64> {
        let inv = inv_sqrt_degrees(graph).unwrap();
        let mut lap = Array2::<f64>::eye(graph.n);
        for i in 0..graph.n {
            for (j, w) in graph.row(i) {
                lap[[i, j]] -= inv[i] * w * inv[j];
            }
        }
        lap
    }

    /// Largest principal-angle sine between the column spans of `a` and `b`
    /// (both with orthonormal columns): the spectral norm of `(I - B B') A`,
    /// bounded here by its Frobenius norm.
    fn subspace_sine(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
        let projected = a - &b.dot(&b.t().dot(a));
        projected.iter().map(|v| v * v).sum::<f64>().sqrt()
    }

    /// Checks the sparse solver against the dense one on `graph`: eigenvalues
    /// (order and multiplicity) within `value_tol`, the wanted invariant
    /// subspace within `angle_tol`, orthonormal columns, and residuals.
    /// Returns (max eigenvalue error, subspace sine).
    fn agrees_with_dense(graph: &Csr, dim: usize, value_tol: f64, angle_tol: f64) -> (f64, f64) {
        let dense = dense_smallest_nontrivial(graph, dim).unwrap();
        agrees_with(graph, &dense, value_tol, angle_tol)
    }

    /// [`agrees_with_dense`] against a precomputed dense solution, whose
    /// column count sets `dim`.
    fn agrees_with(
        graph: &Csr,
        dense: &(Vec<f64>, Array2<f64>),
        value_tol: f64,
        angle_tol: f64,
    ) -> (f64, f64) {
        let (dense_values, dense_vectors) = dense;
        let dim = dense_values.len();
        let (values, vectors) = lanczos_smallest_nontrivial(graph, dim).unwrap();
        let value_error = values
            .iter()
            .zip(dense_values)
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            value_error <= value_tol,
            "{values:?} vs dense {dense_values:?}"
        );
        for w in values.windows(2) {
            assert!(w[0] <= w[1] + value_tol, "not ascending: {values:?}");
        }
        let gram = vectors.t().dot(&vectors);
        for ((i, j), g) in gram.indexed_iter() {
            let expect = if i == j { 1.0 } else { 0.0 };
            assert!((g - expect).abs() < 1e-10, "not orthonormal");
        }
        let lap = dense_laplacian(graph);
        for (c, &mu) in values.iter().enumerate() {
            let x = vectors.column(c);
            let r = (&lap.dot(&x) - &(&x * mu))
                .iter()
                .map(|v| v * v)
                .sum::<f64>()
                .sqrt();
            assert!(r < 1e-4 * mu.abs().max(1e-5) + 1e-12, "residual {r}");
        }
        let sine = subspace_sine(&vectors, dense_vectors);
        assert!(sine <= angle_tol, "subspace sine {sine}");
        (value_error, sine)
    }

    #[test]
    fn repeated_cycle_eigenvalues_keep_their_multiplicity() {
        // Codex's case: the first nontrivial eigenvalue of a cycle,
        // 1 - cos(2 pi / n), is double; both members must come back, not the
        // first member and the next frequency.
        for n in [101, 102, 128, 200, 400] {
            let g = ring(n);
            let (values, _) = lanczos_smallest_nontrivial(&g, 2).unwrap();
            let expected = 1.0 - (2.0 * std::f64::consts::PI / n as f64).cos();
            for v in &values {
                // The next frequency is about four times larger; the solver's
                // ARPACK-style residual rule leaves errors far below 1e-6.
                assert!((v - expected).abs() < 1e-6 * expected, "n={n}: {values:?}");
            }
        }
        // Subspace too, against the dense solver (Jacobi is slow above this).
        agrees_with_dense(&ring(101), 2, 1e-12, 1e-3);
    }

    #[test]
    fn weakly_joined_twin_chains_find_the_separation_mode() {
        let g = twin_chains(60);
        let (values, _) = lanczos_smallest_nontrivial(&g, 2).unwrap();
        // Dense: 6.8735691980e-6 and 1.3686207740913e-3.
        assert!((values[0] - 6.873_569_198e-6).abs() < 1e-12, "{values:?}");
        assert!(
            (values[1] - 1.368_620_774_091_3e-3).abs() < 1e-11,
            "{values:?}"
        );
        agrees_with_dense(&g, 2, 1e-11, 1e-3);
    }

    #[test]
    fn full_deflated_space_is_solved_exactly() {
        // Codex's case: n = 102, dim = 51 takes the basis to n - 1 vectors.
        let g = ring(102);
        let (values, vectors) = lanczos_smallest_nontrivial(&g, 51).unwrap();
        let (dense_values, _) = dense_smallest_nontrivial(&g, 51).unwrap();
        for (a, b) in values.iter().zip(&dense_values) {
            assert!((a - b).abs() < 1e-10, "{values:?} vs {dense_values:?}");
        }
        assert_eq!(vectors.ncols(), 51);
        // dim = 50 ends between eigenvalue pairs, so the subspace is unique.
        agrees_with_dense(&g, 50, 1e-10, 1e-8);
    }

    /// Random connected sparse graphs above the dense limit: a random
    /// spanning tree plus random chords, random weights in (0.1, 2].
    #[test]
    fn random_sparse_graphs_agree_with_dense_solver() {
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let mut worst_sine = 0.0_f64;
        let mut worst_value = 0.0_f64;
        let mut compared = 0;
        for trial in 0..24 {
            let n = 101 + (trial * 7) % 20;
            let dim = 2 + trial % 3;
            let mut edges = Vec::new();
            for v in 1..n {
                let parent = rng.random_range(0..v);
                edges.push((v, parent, uniform(&mut rng, 0.1, 2.0)));
            }
            for _ in 0..n {
                let (a, b) = (rng.random_range(0..n), rng.random_range(0..n));
                if a != b {
                    edges.push((a, b, uniform(&mut rng, 0.1, 2.0)));
                }
            }
            let g = weighted(n, &edges);
            // The wanted subspace is unique only when the next eigenvalue is
            // separated; eigenvalues are compared regardless.
            let (all_values, all_vectors) = dense_smallest_nontrivial(&g, dim + 1).unwrap();
            let gap = all_values[dim] - all_values[dim - 1];
            let angle_tol = if gap > 1e-3 * all_values[dim] {
                1e-3
            } else {
                f64::INFINITY
            };
            let dense = (
                all_values[..dim].to_vec(),
                all_vectors.slice(ndarray::s![.., ..dim]).to_owned(),
            );
            let (value_error, sine) = agrees_with(&g, &dense, 1e-9, angle_tol);
            worst_value = worst_value.max(value_error);
            if angle_tol.is_finite() {
                worst_sine = worst_sine.max(sine);
                compared += 1;
            }
        }
        assert!(compared >= 20, "only {compared} graphs had a gap");
        assert!(worst_value < 1e-9 && worst_sine < 1e-3);
        eprintln!(
            "24 graphs: worst eigenvalue error {worst_value:e}, worst subspace sine {worst_sine:e}"
        );
    }

    /// Codex's PR #19 re-check case: a 120-cycle whose every sixth edge is
    /// weak (weight `eps * (1 + i / 1000)`), i.e. 20 chains joined by weak
    /// links. Its smallest eigenvalues are tightly clustered; with a fixed
    /// 32-vector basis the solver ran out of restarts. Against dense:
    /// eigenvalues always, subspace where the next eigenvalue is separated.
    #[test]
    fn weakly_linked_chains_with_clustered_eigenvalues_converge() {
        let n = 120;
        for eps in [3e-3, 1e-3, 3e-4, 1e-4] {
            let edges: Vec<(usize, usize, f64)> = (0..n)
                .map(|i| {
                    let w = if i % 6 == 5 {
                        eps * (1.0 + i as f64 / 1000.0)
                    } else {
                        1.0
                    };
                    (i, (i + 1) % n, w)
                })
                .collect();
            let g = weighted(n, &edges);
            let (all_values, all_vectors) = dense_smallest_nontrivial(&g, 4).unwrap();
            for count in [2, 3] {
                let dense = (
                    all_values[..count].to_vec(),
                    all_vectors.slice(ndarray::s![.., ..count]).to_owned(),
                );
                let gap = all_values[count] - all_values[count - 1];
                let angle_tol = if gap > 1e-2 * all_values[count] {
                    // Davis-Kahan with the acceptance residual.
                    (10.0 * 1e-4 * all_values[count - 1] / gap).max(1e-6)
                } else {
                    f64::INFINITY
                };
                let value_tol = 1e-6 * all_values[count - 1];
                agrees_with(&g, &dense, value_tol, angle_tol);
            }
        }
    }

    /// A failed expansion on a partial basis is not convergence: with pushes
    /// refused after the first restart's basis, the solver must return only a
    /// result that passes the residual test, or none.
    #[test]
    fn failed_expansion_on_a_partial_basis_is_not_accepted_unverified() {
        let g = twin_chains(60);
        let lap = dense_laplacian(&g);
        for budget in [4, 8, 20, 40] {
            test_hooks::refuse_pushes_after(Some(budget));
            let result = lanczos_smallest_nontrivial(&g, 2);
            test_hooks::refuse_pushes_after(None);
            if let Some((values, vectors)) = result {
                for (c, &mu) in values.iter().enumerate() {
                    let x = vectors.column(c);
                    let r = (&lap.dot(&x) - &(&x * mu))
                        .iter()
                        .map(|v| v * v)
                        .sum::<f64>()
                        .sqrt();
                    assert!(r <= 1e-4 * mu.max(1e-5), "budget {budget}: residual {r}");
                }
            }
        }
        // Small budgets cannot reach the twin chains' separation mode.
        test_hooks::refuse_pushes_after(Some(8));
        assert!(lanczos_smallest_nontrivial(&g, 2).is_none());
        test_hooks::refuse_pushes_after(None);
        assert!(lanczos_smallest_nontrivial(&g, 2).is_some());
    }

    #[test]
    fn sparse_solver_is_deterministic() {
        let g = twin_chains(60);
        let a = lanczos_smallest_nontrivial(&g, 2).unwrap();
        let b = lanczos_smallest_nontrivial(&g, 2).unwrap();
        assert_eq!(a.0, b.0);
        assert_eq!(a.1, b.1);
    }

    #[test]
    fn many_component_centroids_use_the_sparse_solver_and_agree_with_dense() {
        // 130 centroids (> DENSE_LIMIT) at random positions: the sparse path
        // must reproduce the dense embedding, sign convention included.
        let c = 130;
        let mut rng = ChaCha8Rng::seed_from_u64(11);
        let points: Vec<(f64, f64)> = (0..c)
            .map(|_| (uniform(&mut rng, 0.0, 6.0), uniform(&mut rng, 0.0, 6.0)))
            .collect();
        let affinity = Array2::from_shape_fn((c, c), |(i, j)| {
            let (dx, dy) = (points[i].0 - points[j].0, points[i].1 - points[j].1);
            (-(dx * dx + dy * dy)).exp()
        });
        let sparse = sklearn_spectral_embedding(&affinity, 2).unwrap();
        // Dense reference, as computed for <= DENSE_LIMIT centroids.
        let dd: Vec<f64> = (0..c)
            .map(|i| {
                (0..c)
                    .filter(|&j| j != i)
                    .map(|j| affinity[[i, j]])
                    .sum::<f64>()
                    .sqrt()
            })
            .collect();
        let lap = Array2::from_shape_fn((c, c), |(i, j)| {
            if i == j {
                1.0
            } else {
                -affinity[[i, j]] / (dd[i] * dd[j])
            }
        });
        let (values, vectors) = symmetric_eigen(lap).unwrap();
        let mut order: Vec<usize> = (0..c).collect();
        order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
        assert!(
            values[order[3]] - values[order[2]] > 1e-2,
            "need separated eigenvalues"
        );
        for col in 0..2 {
            let scaled: Vec<f64> = (0..c)
                .map(|r| vectors[[r, order[col + 1]]] / dd[r])
                .collect();
            let arg = (0..c)
                .max_by(|&a, &b| scaled[a].abs().total_cmp(&scaled[b].abs()))
                .unwrap();
            let sign = scaled[arg].signum();
            for r in 0..c {
                let expected = sign * scaled[r];
                assert!((sparse[[r, col]] - expected).abs() < 1e-4, "{col},{r}");
            }
        }
    }

    #[test]
    fn too_small_a_graph_falls_back_and_says_so() {
        let mut rng = ChaCha8Rng::seed_from_u64(0);
        let mut fell_back = false;
        let emb = spectral_layout(None, &ring(3), 2, &mut rng, &mut fell_back);
        assert!(!fell_back, "3 vertices give 2 nontrivial eigenvectors");
        assert_eq!(emb.dim(), (3, 2));
        let two = Csr::from_rows(vec![vec![(1, 1.0)], vec![(0, 1.0)]]);
        spectral_layout(None, &two, 2, &mut rng, &mut fell_back);
        assert!(fell_back);
    }

    #[test]
    fn components_are_labelled_by_lowest_vertex() {
        let rows = vec![
            vec![(3, 1.0)],
            vec![(2, 1.0)],
            vec![(1, 1.0)],
            vec![(0, 1.0)],
            vec![],
        ];
        let (n, labels) = connected_components(&Csr::from_rows(rows));
        assert_eq!(n, 3);
        assert_eq!(labels, vec![0, 1, 1, 0, 2]);
    }

    // A stop inside any solver is `Err(Halt)`: never a fallback, and no work
    // after it. The latch hides these from the public API (the next
    // checkpoint would halt anyway), so they are checked here.

    /// An observer that breaks at its `stop_at`-th event, counting calls.
    fn break_at(
        stop_at: usize,
        calls: &Cell<usize>,
    ) -> Checkpoints<
        crate::progress::Watch<impl FnMut(&crate::Progress) -> std::ops::ControlFlow<()> + '_>,
    > {
        Checkpoints::new(crate::progress::Watch(move |_: &crate::Progress| {
            calls.set(calls.get() + 1);
            if calls.get() == stop_at {
                std::ops::ControlFlow::Break(())
            } else {
                std::ops::ControlFlow::Continue(())
            }
        }))
    }

    use std::cell::Cell;

    /// The normalized adjacency of a ring, as `block_largest` applies it.
    fn ring_apply(n: usize, products: &Cell<usize>) -> impl Fn(&[f64], &mut [f64]) + '_ {
        move |x: &[f64], y: &mut [f64]| {
            products.set(products.get() + 1);
            for i in 0..n {
                y[i] = 0.5 * (x[(i + n - 1) % n] + x[(i + 1) % n]);
            }
        }
    }

    #[test]
    fn block_solver_stops_at_its_entry() {
        let (calls, products) = (Cell::new(0), Cell::new(0));
        let apply = ring_apply(200, &products);
        let result = block_largest(200, &apply, None, 3, None, &mut break_at(1, &calls));
        assert_eq!(result, Err(Halt));
        assert_eq!(calls.get(), 1);
        assert_eq!(products.get(), 0, "no product after a stop at entry");
    }

    #[test]
    fn block_solver_stops_after_a_unit_without_more_products() {
        let (calls, products) = (Cell::new(0), Cell::new(0));
        let at_break = Cell::new(None);
        let apply = ring_apply(200, &products);
        let mut checkpoints = Checkpoints::new(crate::progress::Watch(|_: &crate::Progress| {
            calls.set(calls.get() + 1);
            if calls.get() == 2 {
                at_break.set(Some(products.get()));
                std::ops::ControlFlow::Break(())
            } else {
                std::ops::ControlFlow::Continue(())
            }
        }));
        let result = block_largest(200, &apply, None, 3, None, &mut checkpoints);
        assert_eq!(result, Err(Halt));
        assert_eq!(calls.get(), 2);
        assert_eq!(
            Some(products.get()),
            at_break.get(),
            "products ran after the stop"
        );
    }

    #[test]
    fn a_stop_in_the_whole_graph_solve_is_not_a_fallback() {
        let calls = Cell::new(0);
        let mut fell_back = false;
        let mut rng = ChaCha8Rng::seed_from_u64(0);
        let result = spectral_layout_observed(
            None,
            &ring(20),
            2,
            &mut rng,
            &mut fell_back,
            &mut break_at(1, &calls),
        );
        assert_eq!(result, Err(Halt));
        assert!(!fell_back);
        assert_eq!(calls.get(), 1);
    }

    #[test]
    fn a_stop_in_a_component_solve_is_not_a_fallback() {
        // Two rings of 20: two components, each laid out by the dense solver.
        let mut rows: Vec<Vec<(usize, f64)>> = Vec::new();
        for offset in [0, 20] {
            for i in 0..20 {
                rows.push(vec![
                    (offset + (i + 19) % 20, 1.0),
                    (offset + (i + 1) % 20, 1.0),
                ]);
            }
        }
        let graph = Csr::from_rows(rows);
        assert_eq!(connected_components(&graph).0, 2);
        let calls = Cell::new(0);
        let mut fell_back = false;
        let mut rng = ChaCha8Rng::seed_from_u64(0);
        let result = spectral_layout_observed(
            None,
            &graph,
            2,
            &mut rng,
            &mut fell_back,
            &mut break_at(1, &calls),
        );
        assert_eq!(result, Err(Halt));
        assert!(!fell_back);
    }

    #[test]
    fn a_stop_in_the_centroid_solve_is_not_a_fallback() {
        // Six components (more than 2 * dim), so their centroids are embedded.
        let data = Array2::from_shape_fn((12, 2), |(i, j)| (i / 2) as f64 * 3.0 + j as f64);
        let labels: Vec<usize> = (0..12).map(|i| i / 2).collect();
        let calls = Cell::new(0);
        let mut fell_back = false;
        let mut rng = ChaCha8Rng::seed_from_u64(0);
        let result = component_layout_observed(
            Some((data.view(), DistanceMetric::Euclidean)),
            6,
            &labels,
            2,
            &mut rng,
            &mut fell_back,
            &mut break_at(1, &calls),
        );
        assert_eq!(result, Err(Halt));
        assert!(!fell_back);
        assert_eq!(calls.get(), 1);
    }
}

/// Agreement with umap-learn 0.6.0's `spectral_layout` on its own fuzzy graphs;
/// fixture from tests/umap_helpers/generate_spectral_fixture.py.
#[cfg(test)]
mod reference {
    use super::*;
    use serde_json::Value;

    const FIXTURE: &str = include_str!("../../../tests/umap_helpers/spectral_layout.json");

    fn matrix(v: &Value) -> Array2<f64> {
        let rows: Vec<Vec<f64>> = v
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                r.as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap())
                    .collect()
            })
            .collect();
        Array2::from_shape_fn((rows.len(), rows[0].len()), |(i, j)| rows[i][j])
    }

    fn usizes(v: &Value) -> Vec<usize> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| usize::try_from(x.as_u64().unwrap()).unwrap())
            .collect()
    }

    fn load(name: &str) -> (Value, Array2<f64>, Csr) {
        let all: Value = serde_json::from_str(FIXTURE).unwrap();
        let case = all["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["name"] == name)
            .unwrap()
            .clone();
        let x = matrix(&case["x"]);
        let (r, c) = (usizes(&case["rows"]), usizes(&case["cols"]));
        let w: Vec<f64> = case["weights"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let mut rows = vec![Vec::new(); x.nrows()];
        for ((&i, &j), &wt) in r.iter().zip(&c).zip(&w) {
            rows[i].push((j, wt));
        }
        (case, x, Csr::from_rows(rows))
    }

    /// Each column of `ours` equals +-(the matching column of `expected`) after
    /// both are scaled to unit norm.
    fn assert_columns_match_up_to_sign(ours: &Array2<f64>, expected: &Array2<f64>, tol: f64) {
        for c in 0..ours.ncols() {
            let (a, b) = (ours.column(c), expected.column(c));
            let cos = a.dot(&b) / (a.dot(&a).sqrt() * b.dot(&b).sqrt());
            assert!(cos.abs() > 1.0 - tol, "column {c}: |cos| = {}", cos.abs());
        }
    }

    fn connected(name: &str) {
        let (case, x, g) = load(name);
        assert_eq!(case["n_components"], 1);
        let mut rng = ChaCha8Rng::seed_from_u64(0);
        let ours = spectral_layout(
            Some((x.view(), DistanceMetric::Euclidean)),
            &g,
            2,
            &mut rng,
            &mut false,
        );
        assert_columns_match_up_to_sign(&ours, &matrix(&case["layout"]), 1e-6);
    }

    /// The retained eigenvalues (2nd and 3rd smallest) are separated from each
    /// other and from the next one, so each eigenvector is unique up to sign
    /// and a dense and a sparse solver must agree up to sign.
    fn assert_distinct_leading_eigenvalues(case: &Value) {
        let ev: Vec<f64> = case["eigenvalues"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        for w in ev[1..].windows(2) {
            assert!(w[1] - w[0] > 0.1 * w[1], "eigenvalues too close: {ev:?}");
        }
    }

    /// Initial embedding after legacy noise and [0, 10] min-max, against
    /// umap-learn's (different noise draws; flipping a column's sign maps it
    /// to `10 - column` after min-max).
    fn rescaled_init_matches(name: &str) {
        let (case, x, g) = load(name);
        assert_distinct_leading_eigenvalues(&case);
        let mut rng = ChaCha8Rng::seed_from_u64(0);
        let mut ours = spectral_layout(
            Some((x.view(), DistanceMetric::Euclidean)),
            &g,
            2,
            &mut rng,
            &mut false,
        );
        super::super::init::noisy_scale_coords(&mut ours, &mut rng, 10.0, 0.0001);
        super::super::init::rescale_to_box(&mut ours);
        let expected = matrix(&case["init_rescaled"]);
        for c in 0..2 {
            let (a, b) = (ours.column(c), expected.column(c));
            let lo =
                |col: ndarray::ArrayView1<f64>| col.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = |col: ndarray::ArrayView1<f64>| col.iter().copied().fold(0.0_f64, f64::max);
            assert_eq!((lo(a), hi(a)), (0.0, 10.0), "column {c} spans [0, 10]");
            let err = |flip: bool| {
                a.iter()
                    .zip(b.iter())
                    .map(|(&p, &q)| (if flip { 10.0 - p } else { p } - q).abs())
                    .fold(0.0_f64, f64::max)
            };
            let best = err(false).min(err(true));
            assert!(best < 1e-3, "column {c}: max abs difference {best}");
        }
    }

    #[test]
    fn rescaled_init_dense_path_matches_umap_learn() {
        rescaled_init_matches("connected_dense_path");
    }

    #[test]
    fn rescaled_init_lanczos_path_matches_umap_learn() {
        rescaled_init_matches("connected_lanczos_path");
    }

    #[test]
    fn connected_graph_dense_path_matches_umap_learn() {
        let (_, x, _) = load("connected_dense_path");
        assert!(x.nrows() <= DENSE_LIMIT);
        connected("connected_dense_path");
    }

    #[test]
    fn connected_graph_lanczos_path_matches_umap_learn() {
        let (_, x, _) = load("connected_lanczos_path");
        assert!(x.nrows() > DENSE_LIMIT);
        connected("connected_lanczos_path");
    }

    #[test]
    fn disconnected_graph_uses_multi_component_layout() {
        let (case, x, g) = load("disconnected_six");
        let (n_comp, labels) = connected_components(&g);
        assert_eq!(n_comp, 6);
        assert_eq!(labels, usizes(&case["labels"]));

        // Meta layout of component centroids: sklearn's sign convention is
        // deterministic, so this matches exactly, sign included.
        let mut rng = ChaCha8Rng::seed_from_u64(0);
        let meta = component_layout(
            Some((x.view(), DistanceMetric::Euclidean)),
            n_comp,
            &labels,
            2,
            &mut rng,
            &mut false,
        );
        let expected_meta = matrix(&case["meta"]);
        for (a, b) in meta.iter().zip(expected_meta.iter()) {
            assert!((a - b).abs() < 1e-6, "meta {a} vs {b}");
        }

        // Within each component: offset from its meta centre is that
        // component's spectral layout scaled to half the nearest-centre gap.
        let ours = spectral_layout(
            Some((x.view(), DistanceMetric::Euclidean)),
            &g,
            2,
            &mut rng,
            &mut false,
        );
        let expected = matrix(&case["layout"]);
        for label in 0..n_comp {
            let rows: Vec<usize> = (0..labels.len()).filter(|&v| labels[v] == label).collect();
            let offset = |m: &Array2<f64>| {
                Array2::from_shape_fn((rows.len(), 2), |(r, d)| m[[rows[r], d]] - meta[[label, d]])
            };
            let (a, b) = (offset(&ours), offset(&expected));
            assert_columns_match_up_to_sign(&a, &b, 1e-6);
            let max_abs = |m: &Array2<f64>| m.iter().fold(0.0_f64, |s, &v| s.max(v.abs()));
            assert!((max_abs(&a) - max_abs(&b)).abs() < 1e-6);
        }
    }
}
