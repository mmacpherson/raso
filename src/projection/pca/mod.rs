//! Pure-Rust centered PCA, probabilistic PCA, uncentered SVD and kernel PCA.
//!
//! Exact PCA uses a scale-normalized covariance Jacobi solver; probabilistic PCA
//! fits a low-rank latent Gaussian model in closed form or by expectation
//! maximization.
#[allow(
    clippy::module_inception,
    reason = "the module is named after its estimator"
)]
mod pca;
pub use pca::{Pca, PcaError};

mod ppca;
pub use ppca::{Ppca, PpcaError, PpcaSolver, PpcaStop};

#[cfg(feature = "svd")]
mod truncated_svd;
#[cfg(feature = "svd")]
pub use truncated_svd::{SvdError, TruncatedSvd};

#[cfg(feature = "kernel-pca")]
mod kernel_pca;
#[cfg(feature = "kernel-pca")]
pub use kernel_pca::{Kernel, KernelPca, KernelPcaError};
