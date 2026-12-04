//! The distance metric shared by every metric-aware algorithm.

use ndarray::ArrayView1;
use thiserror::Error;

/// Distance metric accepted by UMAP, t-SNE, HDBSCAN, DBSCAN and agglomerative
/// clustering. The same type is re-exported at each algorithm's module path.
///
/// Cosine distance uses a fixed convention for zero vectors: two zero vectors
/// are at distance 0, and a zero vector is at distance 1 from any nonzero one.
///
/// Each algorithm evaluates the metric with its own internal arithmetic (for
/// example, UMAP and HDBSCAN accumulate Euclidean distance as a square root of
/// summed squares). [`DistanceMetric::distance`] is the validated reference
/// evaluation, not necessarily bit-identical to every algorithm's.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DistanceMetric {
    /// Euclidean (L2) distance. The default.
    #[default]
    Euclidean,
    /// Cosine distance, one minus the cosine similarity; in `[0, 2]`.
    Cosine,
    /// Manhattan (L1) distance, the sum of absolute coordinate differences.
    Manhattan,
}

/// Why [`DistanceMetric::distance`] could not produce a distance.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum DistanceError {
    /// The two vectors have different lengths.
    #[error("vectors have different lengths: {expected} and {got}")]
    FeatureMismatch {
        /// Length of the first vector.
        expected: usize,
        /// Length of the second vector.
        got: usize,
    },
    /// Either vector contains NaN or infinite values.
    #[error("input contains non-finite values")]
    NonFiniteInput,
    /// The distance between finite vectors is too large to represent as a
    /// finite `f64`.
    #[error("distance exceeds floating-point range")]
    Overflow,
}

impl DistanceMetric {
    /// Exact distance between two equal-length finite vectors.
    ///
    /// Euclidean distance is accumulated with `hypot`, and cosine distance is
    /// computed from scale-normalized vectors, so neither overflows or
    /// underflows in intermediates for any finite input.
    pub fn distance(
        self,
        a: ArrayView1<'_, f64>,
        b: ArrayView1<'_, f64>,
    ) -> Result<f64, DistanceError> {
        if a.len() != b.len() {
            return Err(DistanceError::FeatureMismatch {
                expected: a.len(),
                got: b.len(),
            });
        }
        if a.iter().chain(b.iter()).any(|v| !v.is_finite()) {
            return Err(DistanceError::NonFiniteInput);
        }
        let d = match self {
            Self::Euclidean => crate::pairwise::euclidean_hypot(a, b),
            Self::Manhattan => a.iter().zip(b).map(|(&x, &y)| (x - y).abs()).sum(),
            Self::Cosine => {
                let sa = a.iter().fold(0.0_f64, |s, x| s.max(x.abs()));
                let sb = b.iter().fold(0.0_f64, |s, x| s.max(x.abs()));
                if sa == 0.0 || sb == 0.0 {
                    return Ok(zero_vector_cosine(sa == 0.0, sb == 0.0));
                }
                let na = a.iter().map(|x| (x / sa).powi(2)).sum::<f64>().sqrt();
                let nb = b.iter().map(|x| (x / sb).powi(2)).sum::<f64>().sqrt();
                (0.5 * a
                    .iter()
                    .zip(b)
                    .map(|(x, y)| (x / sa / na - y / sb / nb).powi(2))
                    .sum::<f64>())
                .clamp(0.0, 2.0)
            }
        };
        if d.is_finite() {
            Ok(d)
        } else {
            Err(DistanceError::Overflow)
        }
    }
}

/// Cosine distance when at least one operand is the zero vector: 0 if both
/// are zero, 1 if exactly one is. Only meaningful when `a_zero || b_zero`.
pub(crate) fn zero_vector_cosine(a_zero: bool, b_zero: bool) -> f64 {
    if a_zero && b_zero { 0.0 } else { 1.0 }
}

/// True when every coordinate is exactly zero (either sign).
#[cfg(any(feature = "umap", feature = "hdbscan"))]
pub(crate) fn is_zero_vector(v: ArrayView1<'_, f64>) -> bool {
    v.iter().all(|&x| x == 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn zero_vector_cosine_convention() {
        let zero = array![0.0, 0.0];
        let x = array![3.0, 4.0];
        let cos = DistanceMetric::Cosine;
        assert_eq!(cos.distance(zero.view(), zero.view()), Ok(0.0));
        assert_eq!(cos.distance(zero.view(), x.view()), Ok(1.0));
        assert_eq!(cos.distance(x.view(), zero.view()), Ok(1.0));
    }

    #[test]
    fn rejects_invalid_input() {
        let a = array![1.0];
        let b = array![1.0, 2.0];
        let nan = array![f64::NAN];
        let m = DistanceMetric::Manhattan;
        assert_eq!(
            m.distance(a.view(), b.view()),
            Err(DistanceError::FeatureMismatch {
                expected: 1,
                got: 2
            })
        );
        assert_eq!(
            m.distance(nan.view(), a.view()),
            Err(DistanceError::NonFiniteInput)
        );
        let big = array![f64::MAX];
        let neg = array![-f64::MAX];
        assert_eq!(
            m.distance(big.view(), neg.view()),
            Err(DistanceError::Overflow)
        );
    }
}
