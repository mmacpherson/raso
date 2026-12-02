pub mod affinity;
pub mod distance;
pub mod error;
pub mod tsne;

pub use affinity::joint_probabilities;
pub use distance::DistanceMetric;
pub use error::TsneError;
pub use tsne::Tsne;
