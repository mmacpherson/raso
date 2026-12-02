use ndarray::ArrayView1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistanceMetric {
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
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        .sqrt()
}

pub fn cosine(a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>) -> f64 {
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

pub fn manhattan(a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>) -> f64 {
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
        assert_relative_eq!(cosine(a.view(), b.view()), 0.0);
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
        assert_relative_eq!(DistanceMetric::Euclidean.distance(a.view(), b.view()), 5.0);
        assert_relative_eq!(DistanceMetric::Manhattan.distance(a.view(), b.view()), 7.0);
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
                m.distance(a.view(), b.view()),
                m.distance(b.view(), a.view())
            );
        }
    }

    #[test]
    fn triangle_inequality() {
        let a = array![0.0, 0.0];
        let b = array![3.0, 0.0];
        let c = array![3.0, 4.0];
        for m in [DistanceMetric::Euclidean, DistanceMetric::Manhattan] {
            let ab = m.distance(a.view(), b.view());
            let bc = m.distance(b.view(), c.view());
            let ac = m.distance(a.view(), c.view());
            assert!(ac <= ab + bc + 1e-10);
        }
    }
}
