//! Pure-Rust manifold projection and density clustering.
//!
//! `raso` re-exports the workspace algorithm crates behind feature flags
//! (`umap` and `hdbscan`, both enabled by default alongside `parallel`).
//! Disable default features (or omit `parallel`) for single-threaded or
//! `wasm32-unknown-unknown` builds.

#[cfg(feature = "umap")]
pub use raso_umap as umap;

#[cfg(feature = "hdbscan")]
pub use raso_hdbscan as hdbscan;

#[cfg(feature = "tsne")]
pub use raso_tsne as tsne;
