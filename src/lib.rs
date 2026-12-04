//! Pure-Rust dimensionality reduction and clustering.
//!
//! `raso` organizes its algorithms into two namespaces:
//!
//! - [`projection`]: PCA, truncated SVD, kernel PCA, probabilistic PCA,
//!   classical MDS, spectral embedding, Isomap, PaCMAP, t-SNE and UMAP
//! - [`cluster`]: HDBSCAN, k-means, DBSCAN, agglomerative clustering and
//!   Gaussian mixtures
//!
//! Every algorithm is always compiled. The one Cargo feature, `parallel`
//! (Rayon, on by default), can be disabled for single-threaded or
//! `wasm32-unknown-unknown` builds.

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
pub mod projection;

/// Internal functions that raso's own integration tests call directly.
///
/// Not part of the public API: these items have no stability guarantee and
/// may change or disappear in any release, including a patch release.
#[doc(hidden)]
pub mod __internal {
    pub use crate::projection::pacmap::objective::{
        PairKind, pair_objective_gradient, phase_weights,
    };
    pub use crate::projection::tsne::affinity::joint_probabilities;
    pub use crate::projection::umap::distance::euclidean;
    pub use crate::projection::umap::graph::{FuzzyGraph, fuzzy_simplicial_set};
    pub use crate::projection::umap::nn::{NnIndex, knn_search};
}
