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

    /// An explicit `min_samples` counts neighbours other than the point
    /// itself, so it can be at most `n_samples - 1`.
    #[error("min_samples ({min_samples}) must be less than n_samples ({n_samples})")]
    MinSamplesTooLarge {
        min_samples: usize,
        n_samples: usize,
    },

    #[error("cluster_selection_epsilon must be >= 0.0, got {0}")]
    InvalidEpsilon(f64),

    #[error("input contains non-finite values (NaN or Inf)")]
    NonFiniteInput,
}
