use ndarray::{Array2, ArrayView1, ArrayView2};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DistanceMetric {
    #[default]
    Euclidean,
    Cosine,
    Manhattan,
}

impl DistanceMetric {
    pub fn distance(&self, a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>) -> f64 {
        match self {
            Self::Euclidean => euclidean(a, b),
            Self::Cosine => cosine(a, b),
            Self::Manhattan => manhattan(a, b),
        }
    }
}

pub fn euclidean(a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>) -> f64 {
    // Use hypot accumulation to avoid intermediate squaring overflow/underflow
    // on extreme finite coordinates (e.g. 1e155 or 1e-155).
    a.iter()
        .zip(b.iter())
        .fold(0.0_f64, |acc, (&x, &y)| acc.hypot(x - y))
}

pub fn manhattan(a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| (x - y).abs()).sum()
}

pub fn cosine(a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>) -> f64 {
    let scale_a = a.iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
    let scale_b = b.iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
    if scale_a == 0.0 || scale_b == 0.0 {
        return 0.0;
    }
    let mut dot = 0.0;
    let mut na = 0.0;
    let mut nb = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let sx = x / scale_a;
        let sy = y / scale_b;
        dot += sx * sy;
        na += sx * sx;
        nb += sy * sy;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom == 0.0 {
        0.0
    } else {
        (1.0 - (dot / denom).clamp(-1.0, 1.0)).max(0.0)
    }
}

pub fn pairwise_distances(data: ArrayView2<'_, f64>, metric: DistanceMetric) -> Array2<f64> {
    let n = data.nrows();
    let compute_row = |i: usize| {
        let row_i = data.row(i);
        (0..n)
            .map(|j| {
                if i == j {
                    0.0
                } else {
                    metric.distance(row_i, data.row(j))
                }
            })
            .collect::<Vec<f64>>()
    };

    #[cfg(feature = "parallel")]
    let rows: Vec<Vec<f64>> = (0..n).into_par_iter().map(compute_row).collect();
    #[cfg(not(feature = "parallel"))]
    let rows: Vec<Vec<f64>> = (0..n).map(compute_row).collect();

    let mut dist = Array2::zeros((n, n));
    for (i, row) in rows.into_iter().enumerate() {
        for (j, d) in row.into_iter().enumerate() {
            dist[[i, j]] = d;
        }
    }
    dist
}
