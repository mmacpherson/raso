use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Error)]
#[non_exhaustive]
pub enum TsneError {
    #[error("input has zero samples")]
    EmptyInput,

    #[error("input has zero features")]
    ZeroFeatures,

    #[error("n_components must be at least 1, got {0}")]
    InvalidComponents(usize),

    #[error("perplexity must be positive and finite, got {0}")]
    InvalidPerplexity(f64),

    #[error("perplexity ({perplexity}) must be less than n_samples ({n_samples})")]
    PerplexityTooLarge { perplexity: f64, n_samples: usize },

    #[error("learning_rate must be positive and finite, got {0}")]
    InvalidLearningRate(f64),

    #[error("early_exaggeration must be finite and at least 1.0, got {0}")]
    InvalidEarlyExaggeration(f64),

    #[error("input contains non-finite values (NaN or Inf)")]
    NonFiniteInput,

    #[error("numerical overflow during optimization")]
    NumericalOverflow,

    #[error("initial embedding has shape {got:?}, expected {expected:?} (n_samples, n_components)")]
    InvalidInitialEmbedding {
        expected: [usize; 2],
        got: [usize; 2],
    },

    #[error("initial embedding contains non-finite values")]
    NonFiniteInitialEmbedding,
}
