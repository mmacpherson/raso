//! Spectral initialisation of the fuzzy graph, following umap-learn 0.6.0's
//! legacy (`compatibility_layout=True`) pipeline in `umap/spectral.py`.
//!
//! The embedding is the eigenvectors of the normalized Laplacian
//! `L = I - D^-1/2 W D^-1/2` for the `dim` smallest nontrivial eigenvalues.
//! umap-learn computes the `dim + 1` smallest with ARPACK (`eigsh`, `which="SM"`)
//! and drops the first; here the trivial eigenvector (`sqrt(degree)`, exact for a
//! connected graph) is deflated and a thick-restart Lanczos iteration on the
//! sparse graph finds the next `dim`. Small graphs use the dense Jacobi solver.

use ndarray::{Array2, ArrayView2};
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;

use super::distance::{DistanceMetric, euclidean, metric_distance};
use super::graph::FuzzyGraph;
use crate::linalg::symmetric_eigen;

/// Graphs with at most this many vertices are solved densely with Jacobi.
/// Above it the sparse Lanczos solver is used. Cyclic Jacobi is O(n^3) per
/// sweep: on a 15-NN fuzzy graph (release build) it took 0.3 s at n = 200,
/// 28 s at n = 500 and 149 s at n = 1000, against 1 ms, 9 ms and 46 ms for
/// Lanczos (0.45 s at n = 10 000).
const DENSE_LIMIT: usize = 100;

/// Lanczos basis size cap. umap-learn passes `ncv = max(2k + 1, sqrt(n))` to
/// ARPACK; the cap bounds the O(n * ncv) reorthogonalisation per step.
const MAX_BASIS: usize = 64;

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
pub(crate) fn spectral_layout(
    data: Option<(ArrayView2<'_, f64>, DistanceMetric)>,
    graph: &Csr,
    dim: usize,
    rng: &mut ChaCha8Rng,
) -> Array2<f64> {
    let (n_components, labels) = connected_components(graph);
    if n_components > 1 {
        return multi_component_layout(data, graph, n_components, &labels, dim, rng);
    }
    let n = graph.n;
    let k = dim + 1;
    // spectral.py:651-656 and the solver-failure fallback at 720-727.
    let random_fallback =
        |rng: &mut ChaCha8Rng| Array2::from_shape_simple_fn((n, dim), || uniform(rng, -10.0, 10.0));
    if n < k {
        return random_fallback(rng);
    }
    let solved = if n <= DENSE_LIMIT.max(k) {
        dense_smallest_nontrivial(graph, dim)
    } else {
        lanczos_smallest_nontrivial(graph, dim)
    };
    solved.unwrap_or_else(|| random_fallback(rng))
}

/// Normalized Laplacian eigenvectors `order[1:k]` by the dense Jacobi solver
/// (mirrors spectral.py:669-672 and 716).
fn dense_smallest_nontrivial(graph: &Csr, dim: usize) -> Option<Array2<f64>> {
    let n = graph.n;
    let inv_sqrt = inv_sqrt_degrees(graph)?;
    let mut lap = Array2::<f64>::eye(n);
    for i in 0..n {
        for (j, w) in graph.row(i) {
            lap[[i, j]] -= inv_sqrt[i] * w * inv_sqrt[j];
        }
    }
    let (values, vectors) = symmetric_eigen(lap).ok()?;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
    Some(Array2::from_shape_fn((n, dim), |(r, c)| {
        vectors[[r, order[c + 1]]]
    }))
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

/// Smallest nontrivial eigenvectors of the normalized Laplacian by
/// thick-restart (Krylov-Schur) Lanczos with full reorthogonalisation.
///
/// Works on `A = D^-1/2 W D^-1/2` (same Krylov space as `L = I - A`), wanting
/// its largest eigenvalues, with the trivial eigenvector `sqrt(d)` deflated.
/// Start vector is all ones as in umap-learn's `v0` (spectral.py:683). A Ritz
/// pair is accepted under ARPACK's rule for the `L` problem: residual
/// `<= tol * max(eps^(2/3), |mu|)` with `tol = 1e-4`, `mu = 1 - theta`
/// (spectral.py:682). Gives up (returns `None`) after `5 n` restarts, ARPACK's
/// `maxiter` (spectral.py:684), and the caller falls back to random.
fn lanczos_smallest_nontrivial(graph: &Csr, dim: usize) -> Option<Array2<f64>> {
    let n = graph.n;
    let inv_sqrt = inv_sqrt_degrees(graph)?;
    let mut trivial: Vec<f64> = inv_sqrt.iter().map(|s| 1.0 / s).collect();
    let tn = norm(&trivial);
    trivial.iter_mut().for_each(|v| *v /= tn);

    let apply = |x: &[f64], y: &mut [f64]| {
        for (i, yi) in y.iter_mut().enumerate() {
            let s: f64 = graph.row(i).map(|(j, w)| w * inv_sqrt[j] * x[j]).sum();
            *yi = inv_sqrt[i] * s;
        }
    };

    let nev = dim;
    // Space orthogonal to the trivial vector has dimension n - 1.
    let m = (2 * (dim + 1) + 1)
        .max((n as f64).sqrt() as usize)
        .min(MAX_BASIS.max(2 * nev + 1))
        .min(n - 1);
    if m <= nev {
        return dense_smallest_nontrivial(graph, dim);
    }
    let keep = (nev + (m - nev) / 2).min(m - 1);
    let tol = 1e-4;
    let eps23 = (f64::EPSILON / 2.0).powf(2.0 / 3.0);
    let max_restarts = 5 * n;

    let mut fresh = ChaCha8Rng::seed_from_u64(0x5eed_1a2c);
    let orthogonalize = |w: &mut [f64], basis: &[Vec<f64>], coeffs: Option<&mut [f64]>| {
        let mut local = vec![0.0; basis.len()];
        for _ in 0..2 {
            let c0 = dot(&trivial, w);
            axpy(-c0, &trivial, w);
            for (bi, b) in basis.iter().enumerate() {
                let c = dot(b, w);
                local[bi] += c;
                axpy(-c, b, w);
            }
        }
        if let Some(out) = coeffs {
            out.copy_from_slice(&local);
        }
    };
    let new_direction = |basis: &[Vec<f64>], rng: &mut ChaCha8Rng| -> Option<Vec<f64>> {
        for _ in 0..8 {
            let mut v: Vec<f64> = (0..n).map(|_| uniform(rng, -1.0, 1.0)).collect();
            orthogonalize(&mut v, basis, None);
            let nv = norm(&v);
            if nv > 1e-8 {
                v.iter_mut().for_each(|x| *x /= nv);
                return Some(v);
            }
        }
        None
    };

    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(m + 1);
    let mut start = vec![1.0; n];
    orthogonalize(&mut start, &basis, None);
    let s = norm(&start);
    if s > 1e-8 * (n as f64).sqrt() {
        start.iter_mut().for_each(|x| *x /= s);
        basis.push(start);
    } else {
        // Regular graph: ones is the trivial vector itself.
        basis.push(new_direction(&basis, &mut fresh)?);
    }

    let mut h = Array2::<f64>::zeros((m, m));
    let mut p = 0;
    let mut w = vec![0.0; n];
    for _ in 0..max_restarts {
        let mut beta = 0.0;
        for j in p..m {
            apply(&basis[j], &mut w);
            let mut coeffs = vec![0.0; j + 1];
            orthogonalize(&mut w, &basis[..=j], Some(&mut coeffs));
            for (i, &c) in coeffs.iter().enumerate() {
                h[[i, j]] = c;
                h[[j, i]] = c;
            }
            beta = norm(&w);
            let next = if beta > 1e-12 {
                w.iter().map(|x| x / beta).collect()
            } else {
                // Invariant subspace: continue with a fresh orthogonal direction.
                beta = 0.0;
                new_direction(&basis, &mut fresh)?
            };
            basis.push(next);
        }

        let (theta, y) = symmetric_eigen(h.clone()).ok()?;
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by(|&a, &b| theta[b].total_cmp(&theta[a]));
        let converged = order[..nev].iter().all(|&c| {
            let resid = (beta * y[[m - 1, c]]).abs();
            resid.is_finite() && resid <= tol * eps23.max((1.0 - theta[c]).abs())
        });

        let ritz = |count: usize| -> Vec<Vec<f64>> {
            order[..count]
                .iter()
                .map(|&c| {
                    let mut v = vec![0.0; n];
                    for (r, b) in basis[..m].iter().enumerate() {
                        axpy(y[[r, c]], b, &mut v);
                    }
                    v
                })
                .collect()
        };

        if converged {
            let vecs = ritz(nev);
            return Some(Array2::from_shape_fn((n, dim), |(r, c)| vecs[c][r]));
        }

        let mut kept = ritz(keep);
        let residual = basis.pop().expect("basis has m + 1 vectors");
        h.fill(0.0);
        for (i, &c) in order[..keep].iter().enumerate() {
            h[[i, i]] = theta[c];
        }
        kept.push(residual);
        basis = kept;
        p = keep;
    }
    None
}

/// `multi_component_layout` (spectral.py:194-349, the `if True:` branch).
fn multi_component_layout(
    data: Option<(ArrayView2<'_, f64>, DistanceMetric)>,
    graph: &Csr,
    n_components: usize,
    labels: &[usize],
    dim: usize,
    rng: &mut ChaCha8Rng,
) -> Array2<f64> {
    let meta = if n_components > 2 * dim {
        component_layout(data, n_components, labels, dim, rng)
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
            let emb = spectral_layout(None, &sub, dim, rng);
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
    result
}

/// `component_layout` (spectral.py:20-191): spectral embedding of component
/// centroids with affinity `exp(-d^2)`, as sklearn's `SpectralEmbedding`
/// (`affinity="precomputed"`) computes it, divided by its maximum entry.
fn component_layout(
    data: Option<(ArrayView2<'_, f64>, DistanceMetric)>,
    n_components: usize,
    labels: &[usize],
    dim: usize,
    rng: &mut ChaCha8Rng,
) -> Array2<f64> {
    let Some((data, metric)) = data else {
        // spectral.py:75-77.
        return Array2::from_shape_simple_fn((n_components, dim), || rng.random::<f64>() * 10.0);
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
    let mut emb = sklearn_spectral_embedding(&affinity, dim)
        .unwrap_or_else(|| Array2::from_shape_simple_fn((n_components, dim), || rng.random()));
    let max = emb.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if max.is_finite() && max != 0.0 {
        emb /= max;
    }
    emb
}

/// sklearn `spectral_embedding(affinity, n_components=dim, drop_first=True,
/// norm_laplacian=True)` on a dense affinity: the diagonal is ignored for the
/// degrees, eigenvectors of the normalized Laplacian are scaled by
/// `D^-1/2`, sign-flipped so each vector's largest-magnitude entry is positive,
/// and the first is dropped.
fn sklearn_spectral_embedding(affinity: &Array2<f64>, dim: usize) -> Option<Array2<f64>> {
    let n = affinity.nrows();
    let dd: Vec<f64> = (0..n)
        .map(|i| {
            let deg: f64 = (0..n).filter(|&j| j != i).map(|j| affinity[[i, j]]).sum();
            if deg > 0.0 { deg.sqrt() } else { 1.0 }
        })
        .collect();
    let lap = Array2::from_shape_fn((n, n), |(i, j)| {
        if i == j {
            1.0
        } else {
            -affinity[[i, j]] / (dd[i] * dd[j])
        }
    });
    let (values, vectors) = symmetric_eigen(lap).ok()?;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
    let mut out = Array2::<f64>::zeros((n, dim));
    for c in 0..dim {
        let col = order[c + 1];
        let scaled: Vec<f64> = (0..n).map(|r| vectors[[r, col]] / dd[r]).collect();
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
    Some(out)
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

    fn residual(graph: &Csr, v: &[f64]) -> f64 {
        let inv = inv_sqrt_degrees(graph).unwrap();
        let mut av = vec![0.0; graph.n];
        for (i, out) in av.iter_mut().enumerate() {
            *out = inv[i] * graph.row(i).map(|(j, w)| w * inv[j] * v[j]).sum::<f64>();
        }
        let theta = dot(v, &av) / dot(v, v);
        av.iter()
            .zip(v)
            .map(|(a, x)| (a - theta * x).powi(2))
            .sum::<f64>()
            .sqrt()
    }

    #[test]
    fn lanczos_finds_ring_eigenvectors_orthogonal_to_trivial() {
        // Ring Laplacian eigenvalues 1 - cos(2 pi j / n) are doubly degenerate,
        // so compare spans via residuals and the eigenvalue of the Ritz vectors.
        let g = ring(400);
        let lan = lanczos_smallest_nontrivial(&g, 2).unwrap();
        for c in 0..2 {
            let v: Vec<f64> = lan.column(c).to_vec();
            assert!(residual(&g, &v) < 1e-6);
            let ones_overlap: f64 = v.iter().sum();
            assert!(ones_overlap.abs() < 1e-8);
        }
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
            .map(|x| x.as_u64().unwrap() as usize)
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
        let ours = spectral_layout(Some((x.view(), DistanceMetric::Euclidean)), &g, 2, &mut rng);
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
        let mut ours =
            spectral_layout(Some((x.view(), DistanceMetric::Euclidean)), &g, 2, &mut rng);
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
        );
        let expected_meta = matrix(&case["meta"]);
        for (a, b) in meta.iter().zip(expected_meta.iter()) {
            assert!((a - b).abs() < 1e-6, "meta {a} vs {b}");
        }

        // Within each component: offset from its meta centre is that
        // component's spectral layout scaled to half the nearest-centre gap.
        let ours = spectral_layout(Some((x.view(), DistanceMetric::Euclidean)), &g, 2, &mut rng);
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
