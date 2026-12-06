//! Pure-Rust dimensionality reduction and clustering.
//!
//! `raso` organizes its algorithms into two namespaces:
//!
//! - [`projection`]: PCA, truncated SVD, kernel PCA, probabilistic PCA,
//!   classical MDS, spectral embedding, Isomap, PaCMAP, t-SNE and UMAP
//! - [`cluster`]: HDBSCAN, k-means, DBSCAN, agglomerative clustering and
//!   Gaussian mixtures
//!
//! Each estimator is a parameters type with builder setters, such as
//! [`projection::Pca`]; its `fit` returns a model, such as
//! [`projection::PcaModel`], that holds the fitted results and any
//! out-of-sample methods (`transform`, `predict`). Parameters types also keep
//! `fit_transform` or `fit_predict`, which return the result array directly.
//!
//! Every algorithm is always compiled. The one Cargo feature, `parallel`
//! (Rayon, on by default), can be disabled for single-threaded or
//! `wasm32-unknown-unknown` builds.
//!
//! The hidden `__internal` module is for raso's own tests and carries no
//! stability promise.

// Library-only lints; Cargo.toml's [lints] table holds those for every target.
#![warn(
    missing_docs,
    missing_debug_implementations,
    unreachable_pub,
    // Index and label casts must be shown not to wrap or truncate.
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    // Use From for widening casts so a later narrowing type change fails to compile.
    clippy::cast_lossless,
    clippy::needless_pass_by_value,
    clippy::needless_collect,
    // Builders return Self; dropping the result silently discards the setting.
    clippy::return_self_not_must_use,
    // Every panic site in the library states its invariant with expect().
    clippy::unwrap_used,
    clippy::allow_attributes_without_reason
)]

mod linalg;
mod metric;
pub use metric::{DistanceError, DistanceMetric};

pub mod cluster;
mod pairwise;
mod progress;
pub mod projection;
pub use progress::{Phase, Progress, Restart, Total};

/// Internal functions that raso's own integration tests call directly.
///
/// `__internal` is for raso's own tests and carries no stability promise: it
/// is not part of the public API, and its items may change or disappear in any
/// release, including a patch release.
#[doc(hidden)]
pub mod __internal {
    pub use crate::projection::pacmap::objective::{
        PairKind, pair_objective_gradient, phase_weights,
    };
    pub use crate::projection::tsne::affinity::joint_probabilities;
    pub use crate::projection::umap::graph::fuzzy_simplicial_set;
    pub use crate::projection::umap::nn::knn_search;
}

/// Compile-fail cases for the parameters/model API, with a compiling twin for
/// each; see `tests/compile_fail.md`.
#[cfg(doctest)]
#[doc = include_str!("../tests/compile_fail.md")]
struct CompileFail;
