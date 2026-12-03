//! Embedding-quality measures and the margin rule shared by the t-SNE and
//! PaCMAP reference targets. The definitions follow
//! `tests/fixtures/generate/quality_data.py`.

use super::{count, matrix, real};
use ndarray::Array2;
use serde_json::Value;

/// Other points ordered by distance from each point.
fn order(x: &Array2<f64>) -> Vec<Vec<usize>> {
    (0..x.nrows())
        .map(|i| {
            let distance: Vec<f64> = x
                .rows()
                .into_iter()
                .map(|row| (&row - &x.row(i)).mapv(|v| v * v).sum())
                .collect();
            let mut others: Vec<usize> = (0..x.nrows()).filter(|&j| j != i).collect();
            others.sort_by(|&a, &b| distance[a].total_cmp(&distance[b]).then(a.cmp(&b)));
            others
        })
        .collect()
}

pub struct Measures {
    pub trustworthiness: f64,
    pub preservation: f64,
}

/// scikit-learn's trustworthiness, and the mean fraction of each point's `k`
/// nearest neighbours that stay among its `k` nearest in the embedding.
pub fn measure(high: &Array2<f64>, low: &Array2<f64>, k: usize) -> Measures {
    let n = high.nrows();
    let (high, low) = (order(high), order(low));
    let (mut penalty, mut kept) = (0.0, 0.0);
    for (h, l) in high.iter().zip(&low) {
        for j in &l[..k] {
            let rank = 1 + h.iter().position(|v| v == j).expect("ranked");
            penalty += rank.saturating_sub(k) as f64;
            kept += f64::from(u8::from(rank <= k));
        }
    }
    let normaliser = (n * k * (2 * n - 3 * k - 1)) as f64;
    Measures {
        trustworthiness: 1.0 - 2.0 * penalty / normaliser,
        preservation: kept / (n * k) as f64,
    }
}

/// The Rust measures must reproduce the reference's on its own embedding.
pub fn check_measures(fixture: &Value) {
    let ours = measure(
        &matrix(&fixture["data"]),
        &matrix(&fixture["example_embedding"]),
        count(fixture, "neighbors"),
    );
    let theirs = &fixture["example_measures"];
    super::close(
        "trustworthiness",
        ours.trustworthiness,
        real(theirs, "trustworthiness"),
        1e-12,
    );
    super::close(
        "preservation",
        ours.preservation,
        real(theirs, "preservation"),
        1e-12,
    );
}

/// The mean of raso's values must lie within the reference's observed range
/// width (max - min over its seeds) of the reference mean.
pub fn within_margin(label: &str, ours: &[f64], reference: &Value) {
    let mean = ours.iter().sum::<f64>() / ours.len() as f64;
    let (theirs, margin) = (real(reference, "mean"), real(reference, "margin"));
    assert!(
        (mean - theirs).abs() <= margin,
        "{label}: raso mean {mean:.5} (seeds {:.5}..{:.5}), reference {theirs:.5} +/- {margin:.5}",
        ours.iter().copied().fold(f64::INFINITY, f64::min),
        ours.iter().copied().fold(f64::NEG_INFINITY, f64::max),
    );
}
