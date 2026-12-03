//! Helpers shared by the `*_reference` test targets.
#![allow(dead_code)]

pub mod quality;

use ndarray::{Array1, Array2};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

pub fn load(text: &str) -> Value {
    serde_json::from_str(text).expect("fixture is valid JSON")
}

pub fn numbers(v: &Value) -> Vec<f64> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|x| x.as_f64().expect("number"))
        .collect()
}

pub fn integers(v: &Value) -> Vec<i64> {
    numbers(v).into_iter().map(|x| x as i64).collect()
}

pub fn vector(v: &Value) -> Array1<f64> {
    Array1::from(numbers(v))
}

pub fn matrix(v: &Value) -> Array2<f64> {
    let rows: Vec<Vec<f64>> = v.as_array().expect("rows").iter().map(numbers).collect();
    Array2::from_shape_fn((rows.len(), rows[0].len()), |(i, j)| rows[i][j])
}

pub fn text<'a>(v: &'a Value, key: &str) -> &'a str {
    v[key].as_str().expect("string")
}

pub fn count(v: &Value, key: &str) -> usize {
    v[key].as_u64().expect("count") as usize
}

pub fn real(v: &Value, key: &str) -> f64 {
    v[key].as_f64().expect("number")
}

pub fn close(label: &str, actual: f64, expected: f64, allowed: f64) {
    assert!(
        (actual - expected).abs() <= allowed,
        "{label}: got {actual:e}, expected {expected:e}, allowed {allowed:e}"
    );
}

pub fn normal(rows: usize, cols: usize, seed: u64) -> Array2<f64> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    Array2::from_shape_simple_fn((rows, cols), || StandardNormal.sample(&mut rng))
}

/// Clusters as sets of member indices, independent of label numbering.
/// Negative labels are noise and are left out.
pub fn partition(labels: &[i64]) -> BTreeSet<Vec<usize>> {
    let mut groups = BTreeMap::<i64, Vec<usize>>::new();
    for (i, &label) in labels.iter().enumerate() {
        if label >= 0 {
            groups.entry(label).or_default().push(i);
        }
    }
    groups.into_values().collect()
}

pub fn noise(labels: &[i64]) -> Vec<usize> {
    (0..labels.len()).filter(|&i| labels[i] < 0).collect()
}

pub fn wide(labels: impl IntoIterator<Item = i32>) -> Vec<i64> {
    labels.into_iter().map(i64::from).collect()
}

/// Default relative tolerance for deterministic linear algebra.
pub const TOL: f64 = 1e-9;

/// Compare columns, letting each differ by an overall sign. `scale` of `None`
/// means each expected column's own largest magnitude.
pub fn columns_up_to_sign(
    label: &str,
    actual: &Array2<f64>,
    expected: &Array2<f64>,
    tol: f64,
    scale: Option<f64>,
) {
    assert_eq!(actual.dim(), expected.dim(), "{label}: shape");
    for (j, (a, e)) in actual
        .columns()
        .into_iter()
        .zip(expected.columns())
        .enumerate()
    {
        let sign = if a.dot(&e) < 0.0 { -1.0 } else { 1.0 };
        let scale = scale.unwrap_or_else(|| e.iter().fold(0.0_f64, |m, x| m.max(x.abs())));
        for (i, (&a, &e)) in a.iter().zip(e).enumerate() {
            close(&format!("{label}[{i},{j}]"), sign * a, e, tol * scale);
        }
    }
}

/// Each value within `tol` of the expected one, relative to `scale`.
pub fn values_close(label: &str, actual: &[f64], expected: &[f64], tol: f64, scale: f64) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        close(&format!("{label}[{i}]"), a, e, tol * scale);
    }
}

/// Each value within `tol` relative to its own expected magnitude.
pub fn relative(label: &str, actual: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        close(&format!("{label}[{i}]"), a, e, tol * e.abs());
    }
}

/// Adjusted Rand index of two labellings with non-negative labels.
pub fn adjusted_rand(a: &[i64], b: &[i64]) -> f64 {
    let pairs = |n: usize| (n * n.saturating_sub(1)) as f64 / 2.0;
    let mut table = BTreeMap::<(i64, i64), usize>::new();
    let (mut rows, mut columns) = (BTreeMap::new(), BTreeMap::new());
    for (&i, &j) in a.iter().zip(b) {
        *table.entry((i, j)).or_default() += 1;
        *rows.entry(i).or_insert(0) += 1;
        *columns.entry(j).or_insert(0) += 1;
    }
    let sum = |counts: Vec<usize>| counts.into_iter().map(pairs).sum::<f64>();
    let both = sum(table.into_values().collect());
    let (rows, columns): (f64, f64) = (
        sum(rows.into_values().collect()),
        sum(columns.into_values().collect()),
    );
    let expected = rows * columns / pairs(a.len());
    (both - expected) / ((rows + columns) / 2.0 - expected)
}
