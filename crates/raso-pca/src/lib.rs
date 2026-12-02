//! Pure-Rust centered PCA and probabilistic PCA.
//!
//! Exact PCA uses a scale-normalized covariance Jacobi solver; probabilistic PCA
//! fits a low-rank latent Gaussian model with expectation maximization.
mod pca;
pub use pca::{Pca, PcaError};

mod ppca;
pub use ppca::{Ppca, PpcaError};
