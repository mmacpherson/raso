use thiserror::Error;

/// Invalid parameters or input for [`Tsne`](super::Tsne), or a numerical
/// failure during optimization.
#[derive(Debug, Clone, PartialEq, Error)]
#[non_exhaustive]
pub enum TsneError {
    /// The observer passed to a `fit_with` method asked to stop before the
    /// fit had a usable model.
    #[error("the fit was stopped before it had a usable model")]
    Interrupted,

    /// Input has no rows.
    #[error("input has zero samples")]
    EmptyInput,

    /// Input has no columns.
    #[error("input has zero features")]
    ZeroFeatures,

    /// `n_components` is 0.
    #[error("n_components must be at least 1, got {0}")]
    InvalidComponents(usize),

    /// `perplexity` is zero, negative or not finite.
    #[error("perplexity must be positive and finite, got {0}")]
    InvalidPerplexity(f64),

    /// `perplexity` is not less than the number of samples.
    #[error("perplexity ({perplexity}) must be less than n_samples ({n_samples})")]
    PerplexityTooLarge {
        /// The configured `perplexity`.
        perplexity: f64,
        /// Number of rows in the input.
        n_samples: usize,
    },

    /// `learning_rate` is zero, negative or not finite.
    #[error("learning_rate must be positive and finite, got {0}")]
    InvalidLearningRate(f64),

    /// `early_exaggeration` is less than 1.0 or not finite.
    #[error("early_exaggeration must be finite and at least 1.0, got {0}")]
    InvalidEarlyExaggeration(f64),

    /// Input contains NaN or infinite values.
    #[error("input contains non-finite values (NaN or Inf)")]
    NonFiniteInput,

    /// The embedding, a squared distance between its points, or the final KL
    /// divergence left the finite `f64` range, during optimization or from a
    /// supplied initial embedding.
    #[error("numerical overflow during optimization")]
    NumericalOverflow,

    /// The initial embedding's shape is not `(n_samples, n_components)`.
    #[error("initial embedding has shape {got:?}, expected {expected:?} (n_samples, n_components)")]
    InvalidInitialEmbedding {
        /// Required shape, `[n_samples, n_components]`.
        expected: [usize; 2],
        /// Shape of the supplied initial embedding.
        got: [usize; 2],
    },

    /// The initial embedding contains NaN or infinite values.
    #[error("initial embedding contains non-finite values")]
    NonFiniteInitialEmbedding,
}

impl crate::progress::Interruptible for TsneError {
    fn interrupted() -> Self {
        Self::Interrupted
    }
}
