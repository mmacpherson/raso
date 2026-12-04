//! Hierarchical density-based clustering (HDBSCAN*).
mod condensed_tree;
mod core_distance;
/// Distance functions used by HDBSCAN's pairwise distance matrix.
pub mod distance;
mod error;
mod extraction;
#[allow(
    clippy::module_inception,
    reason = "the module is named after its estimator"
)]
mod hdbscan;
mod membership;
mod mst;

pub use distance::DistanceMetric;
pub use error::HdbscanError;
pub use extraction::ClusterSelectionMethod;
pub use hdbscan::{Hdbscan, HdbscanResult};
