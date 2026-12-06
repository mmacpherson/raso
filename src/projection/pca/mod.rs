//! Pure-Rust centered PCA, probabilistic PCA, uncentered SVD and kernel PCA.
//!
//! PCA uses a scale-normalized covariance Jacobi solver (see its accuracy
//! note); probabilistic PCA fits a low-rank latent Gaussian model in closed
//! form or by expectation maximization.
#[allow(
    clippy::module_inception,
    reason = "the module is named after its estimator"
)]
mod pca;
pub use pca::{Pca, PcaError, PcaModel};

mod ppca;
pub use ppca::{Ppca, PpcaError, PpcaModel, PpcaSolver, PpcaStop};

mod truncated_svd;
pub use truncated_svd::{SvdError, TruncatedSvd, TruncatedSvdModel};

mod kernel_pca;
pub use kernel_pca::{Kernel, KernelPca, KernelPcaError, KernelPcaModel};
