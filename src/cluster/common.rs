use super::ClusterError;
use ndarray::ArrayView2;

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
        return Err(ClusterError::FeatureMismatch {
            expected: features,
            got: data.ncols(),
        });
    }
    if data.iter().any(|x| !x.is_finite()) {
        return Err(ClusterError::NonFiniteInput);
    }
    Ok(())
}
