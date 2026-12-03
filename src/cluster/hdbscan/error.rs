use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Error)]
#[non_exhaustive]
pub enum HdbscanError {
    #[error("input must have at least one sample")]
    EmptyInput,

    #[error("min_cluster_size must be >= 2, got {0}")]
    InvalidMinClusterSize(usize),

    #[error("min_samples must be >= 1, got {0}")]
    InvalidMinSamples(usize),

    #[error("cluster_selection_epsilon must be >= 0.0, got {0}")]
    InvalidEpsilon(f64),

    /// Not returned by any current code path; kept so existing matches compile.
    /// Non-finite input is reported as [`HdbscanError::NonFiniteInput`].
    #[deprecated(note = "never returned; non-finite input is HdbscanError::NonFiniteInput")]
    #[error("all pairwise distances are zero — cannot cluster")]
    DegenerateDistances,

    #[error("input contains non-finite values (NaN or Inf)")]
    NonFiniteInput,
}
