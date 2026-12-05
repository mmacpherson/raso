use thiserror::Error;

/// Invalid parameters or input for [`Hdbscan`](super::Hdbscan).
#[derive(Debug, Clone, PartialEq, Error)]
#[non_exhaustive]
pub enum HdbscanError {
    /// The observer passed to a `fit_with` method asked to stop before the
    /// fit had a usable model.
    #[error("the fit was stopped before it had a usable model")]
    Interrupted,

    /// Input has no rows.
    #[error("input must have at least one sample")]
    EmptyInput,

    /// `min_cluster_size` is less than 2.
    #[error("min_cluster_size must be >= 2, got {0}")]
    InvalidMinClusterSize(usize),

    /// `min_samples` is 0.
    #[error("min_samples must be >= 1, got {0}")]
    InvalidMinSamples(usize),

    /// An explicit `min_samples` counts neighbours other than the point
    /// itself, so it can be at most `n_samples - 1`.
    #[error("min_samples ({min_samples}) must be less than n_samples ({n_samples})")]
    MinSamplesTooLarge {
        /// The configured `min_samples`.
        min_samples: usize,
        /// Number of rows in the input.
        n_samples: usize,
    },

    /// `cluster_selection_epsilon` is negative or not finite.
    #[error("cluster_selection_epsilon must be >= 0.0, got {0}")]
    InvalidEpsilon(f64),

    /// Input contains NaN or infinite values.
    #[error("input contains non-finite values (NaN or Inf)")]
    NonFiniteInput,
}

impl crate::progress::Interruptible for HdbscanError {
    fn interrupted() -> Self {
        Self::Interrupted
    }
}
