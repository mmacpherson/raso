use ndarray::{Array2, ArrayView1, ArrayView2};

pub use crate::metric::DistanceMetric;

/// This algorithm's own evaluation of `metric`, using the free functions below.
pub(crate) fn metric_distance(
    metric: DistanceMetric,
    a: ArrayView1<'_, f64>,
    b: ArrayView1<'_, f64>,
) -> f64 {
    match metric {
        DistanceMetric::Euclidean => euclidean(a, b),
        DistanceMetric::Cosine => cosine(a, b),
        DistanceMetric::Manhattan => manhattan(a, b),
    }
}

pub fn euclidean(a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>) -> f64 {
    crate::pairwise::euclidean_hypot(a, b)
}

pub fn manhattan(a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| (x - y).abs()).sum()
}

pub fn cosine(a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>) -> f64 {
    let scale_a = a.iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
    let scale_b = b.iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
    if scale_a == 0.0 || scale_b == 0.0 {
        return crate::metric::zero_vector_cosine(scale_a == 0.0, scale_b == 0.0);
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
    crate::pairwise::symmetric_matrix(data.nrows(), |i, j| {
        metric_distance(metric, data.row(i), data.row(j))
    })
}
