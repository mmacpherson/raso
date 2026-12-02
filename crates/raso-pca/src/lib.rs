//! Pure-Rust centered PCA, probabilistic PCA, uncentered SVD and kernel PCA.
//!
//! Exact PCA uses a scale-normalized covariance Jacobi solver; probabilistic PCA
//! fits a low-rank latent Gaussian model with expectation maximization.
mod pca;
pub use pca::{Pca, PcaError};

mod ppca;
pub use ppca::{Ppca, PpcaError};

mod truncated_svd;
pub use truncated_svd::{SvdError, TruncatedSvd};

mod kernel_pca;
pub use kernel_pca::{Kernel, KernelPca, KernelPcaError};
