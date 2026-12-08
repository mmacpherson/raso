use thiserror::Error;

/// Invalid parameters or input for [`Umap`](super::Umap).
#[derive(Debug, Clone, PartialEq, Error)]
#[non_exhaustive]
pub enum UmapError {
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

    /// `n_neighbors` is 0.
    #[error("n_neighbors must be at least 1, got {0}")]
    InvalidNeighbors(usize),

    /// `n_neighbors` is not less than the number of samples.
    #[error("n_neighbors ({n_neighbors}) must be less than n_samples ({n_samples})")]
    TooManyNeighbors {
        /// The configured `n_neighbors`.
        n_neighbors: usize,
        /// Number of rows in the input.
        n_samples: usize,
    },

    /// `n_components` is 0.
    #[error("n_components must be at least 1, got {0}")]
    InvalidComponents(usize),

    /// `min_dist` is negative or not finite.
    #[error("min_dist must be non-negative, got {0}")]
    InvalidMinDist(f64),

    /// `spread` is zero, negative or not finite.
    #[error("spread must be positive, got {0}")]
    InvalidSpread(f64),

    /// `min_dist` is greater than `spread`.
    #[error("min_dist ({min_dist}) must not exceed spread ({spread})")]
    MinDistAboveSpread {
        /// The configured `min_dist`.
        min_dist: f64,
        /// The configured `spread`.
        spread: f64,
    },

    /// `learning_rate` is negative or not finite.
    #[error("learning_rate must be finite and non-negative, got {0}")]
    InvalidLearningRate(f64),

    /// Input contains NaN or infinite values.
    #[error("input contains non-finite values (NaN or Inf)")]
    NonFiniteInput,

    /// A value left the finite `f64` range: a neighbour distance between
    /// finite rows (with the Euclidean or cosine metric, coordinates beyond
    /// about `1e154`; with Manhattan, coordinate differences summing beyond
    /// about `1.8e308`), or a coordinate of the embedding, for example when a
    /// very large `learning_rate` makes the optimiser's steps overflow. Also
    /// returned for a fit stopped early whose embedding is not finite.
    #[error("a neighbour distance or the embedding is outside the finite f64 range")]
    NumericalOverflow,

    /// Input to [`transform`](super::UmapModel::transform) has a different number
    /// of features from the training data.
    #[error("input has {got} features, expected {expected}")]
    FeatureMismatch {
        /// Number of features in the training data.
        expected: usize,
        /// Number of features in the input.
        got: usize,
    },
}

impl crate::progress::Interruptible for UmapError {
    fn interrupted() -> Self {
        Self::Interrupted
    }
}
