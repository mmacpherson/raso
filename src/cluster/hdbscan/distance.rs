use crate::metric::{is_zero_vector, zero_vector_cosine};
use ndarray::ArrayView1;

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

/// Euclidean distance, the square root of the summed squared differences.
pub(crate) fn euclidean(a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// Cosine distance, `1 - cos(a, b)`. Two zero vectors are at distance 0,
/// and a zero vector is at distance 1 from any nonzero one.
pub(crate) fn cosine(a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>) -> f64 {
    let (a_zero, b_zero) = (is_zero_vector(a), is_zero_vector(b));
    if a_zero || b_zero {
        return zero_vector_cosine(a_zero, b_zero);
    }
    let dot: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let norm_a: f64 = a.iter().map(|x| x.powi(2)).sum::<f64>().sqrt();
    let norm_b: f64 = b.iter().map(|x| x.powi(2)).sum::<f64>().sqrt();
    let denom = norm_a * norm_b;
    if denom == 0.0 {
        0.0
    } else {
        1.0 - (dot / denom)
    }
}

/// Manhattan distance, the sum of absolute coordinate differences.
pub(crate) fn manhattan(a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use ndarray::array;

    #[test]
    fn euclidean_identical() {
        let a = array![1.0, 2.0, 3.0];
        assert_relative_eq!(euclidean(a.view(), a.view()), 0.0);
    }

    #[test]
    fn euclidean_known() {
        let a = array![0.0, 0.0];
        let b = array![3.0, 4.0];
        assert_relative_eq!(euclidean(a.view(), b.view()), 5.0);
    }

    #[test]
    fn cosine_identical() {
        let a = array![1.0, 2.0, 3.0];
        assert_relative_eq!(cosine(a.view(), a.view()), 0.0, epsilon = 1e-10);
    }

    #[test]
    fn cosine_orthogonal() {
        let a = array![1.0, 0.0];
        let b = array![0.0, 1.0];
        assert_relative_eq!(cosine(a.view(), b.view()), 1.0, epsilon = 1e-10);
    }

    #[test]
    fn cosine_opposite() {
        let a = array![1.0, 0.0];
        let b = array![-1.0, 0.0];
        assert_relative_eq!(cosine(a.view(), b.view()), 2.0, epsilon = 1e-10);
    }

    #[test]
    fn cosine_zero_vector() {
        let a = array![0.0, 0.0];
        let b = array![1.0, 2.0];
        assert_relative_eq!(cosine(a.view(), b.view()), 1.0);
        assert_relative_eq!(cosine(b.view(), a.view()), 1.0);
        assert_relative_eq!(cosine(a.view(), a.view()), 0.0);
    }

    #[test]
    fn manhattan_known() {
        let a = array![1.0, 2.0, 3.0];
        let b = array![4.0, 5.0, 6.0];
        assert_relative_eq!(manhattan(a.view(), b.view()), 9.0);
    }

    #[test]
    fn metric_enum_dispatch() {
        let a = array![0.0, 0.0];
        let b = array![3.0, 4.0];
        assert_relative_eq!(
            metric_distance(DistanceMetric::Euclidean, a.view(), b.view()),
            5.0
        );
        assert_relative_eq!(
            metric_distance(DistanceMetric::Manhattan, a.view(), b.view()),
            7.0
        );
    }

    #[test]
    fn symmetry() {
        let a = array![1.0, 7.0, -3.0];
        let b = array![4.0, -2.0, 5.0];
        for m in [
            DistanceMetric::Euclidean,
            DistanceMetric::Cosine,
            DistanceMetric::Manhattan,
        ] {
            assert_relative_eq!(
                metric_distance(m, a.view(), b.view()),
                metric_distance(m, b.view(), a.view())
            );
        }
    }

    #[test]
    fn triangle_inequality() {
        let a = array![0.0, 0.0];
        let b = array![3.0, 0.0];
        let c = array![3.0, 4.0];
        for m in [DistanceMetric::Euclidean, DistanceMetric::Manhattan] {
            let ab = metric_distance(m, a.view(), b.view());
            let bc = metric_distance(m, b.view(), c.view());
            let ac = metric_distance(m, a.view(), c.view());
            assert!(ac <= ab + bc + 1e-10);
        }
    }
}
