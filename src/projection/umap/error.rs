use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Error)]
#[non_exhaustive]
pub enum UmapError {
    #[error("input has zero samples")]
    EmptyInput,

    #[error("input has zero features")]
    ZeroFeatures,

    #[error("n_neighbors must be at least 1, got {0}")]
    InvalidNeighbors(usize),

    #[error("n_neighbors ({n_neighbors}) must be less than n_samples ({n_samples})")]
    TooManyNeighbors {
        n_neighbors: usize,
        n_samples: usize,
    },

    #[error("n_components must be at least 1, got {0}")]
    InvalidComponents(usize),

    #[error("min_dist must be non-negative, got {0}")]
    InvalidMinDist(f64),

    #[error("spread must be positive, got {0}")]
    InvalidSpread(f64),

    #[error("min_dist ({min_dist}) must not exceed spread ({spread})")]
    MinDistAboveSpread { min_dist: f64, spread: f64 },

    #[error("learning_rate must be finite and non-negative, got {0}")]
    InvalidLearningRate(f64),

    #[error("input contains non-finite values (NaN or Inf)")]
    NonFiniteInput,

    #[error("model has not been fit — call fit() before transform()")]
    NotFit,

    #[error("transform input has {got} features, expected {expected}")]
    DimensionMismatch { expected: usize, got: usize },
}
