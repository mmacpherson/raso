use crate::ClusterError;
use ndarray::{ArrayView1, ArrayView2};

pub(crate) fn validate_data(data: ArrayView2<'_, f64>) -> Result<(), ClusterError> {
    if data.nrows() == 0 || data.ncols() == 0 {
        return Err(ClusterError::InvalidInput("expected nonempty matrix"));
    }
    if data.iter().any(|x| !x.is_finite()) {
        return Err(ClusterError::NonFiniteInput);
    }
    Ok(())
}
pub(crate) fn validate_predict(
    data: ArrayView2<'_, f64>,
    features: usize,
) -> Result<(), ClusterError> {
    if data.ncols() != features {
        return Err(ClusterError::FeatureMismatch);
    }
    if data.iter().any(|x| !x.is_finite()) {
        return Err(ClusterError::NonFiniteInput);
    }
    Ok(())
}
/// Exact distances, including an explicit zero-vector cosine convention.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DistanceMetric {
    #[default]
    Euclidean,
    Cosine,
    Manhattan,
}
impl DistanceMetric {
    pub fn distance(
        self,
        a: ArrayView1<'_, f64>,
        b: ArrayView1<'_, f64>,
    ) -> Result<f64, ClusterError> {
        if a.len() != b.len() {
            return Err(ClusterError::FeatureMismatch);
        }
        if a.iter().chain(b.iter()).any(|v| !v.is_finite()) {
            return Err(ClusterError::NonFiniteInput);
        }
        let d = match self {
            Self::Euclidean => a.iter().zip(b).fold(0.0_f64, |s, (&x, &y)| s.hypot(x - y)),
            Self::Manhattan => a.iter().zip(b).map(|(&x, &y)| (x - y).abs()).sum(),
            Self::Cosine => {
                let sa = a.iter().fold(0.0_f64, |s, x| s.max(x.abs()));
                let sb = b.iter().fold(0.0_f64, |s, x| s.max(x.abs()));
                if sa == 0.0 || sb == 0.0 {
                    return Ok(if sa == sb { 0.0 } else { 1.0 });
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
            Err(ClusterError::NumericalError(
                "distance exceeds floating-point range",
            ))
        }
    }
}
