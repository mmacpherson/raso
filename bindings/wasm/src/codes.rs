//! The stable JavaScript error codes, by explicit table.
//!
//! Each Rust error variant maps to a code. The codes start equal to the variant
//! names but are listed here by hand, so a later Rust rename does not silently
//! change a JavaScript code. The Rust enums are `#[non_exhaustive]`; a variant
//! added without a row here surfaces as `Unknown`, and the TypeScript test of
//! the code table should then gain a row.

use crate::{error, mismatch};
use raso::cluster::ClusterError;
use raso::cluster::hdbscan::HdbscanError;
use raso::projection::manifold::ManifoldError;
use raso::projection::mds::MdsError;
use raso::projection::pacmap::PacmapError;
use raso::projection::pca::{KernelPcaError, PcaError, PpcaError, SvdError};
use raso::projection::tsne::TsneError;
use raso::projection::umap::UmapError;
use wasm_bindgen::JsValue;

/// Turns a Rust error into the thrown object, for one estimator.
pub(crate) trait Coded: std::fmt::Display {
    fn code(&self) -> &'static str;
    fn details(&self) -> Option<js_sys::Object> {
        None
    }
    fn to_js(&self, estimator: &str) -> JsValue {
        error(estimator, self.code(), &self.to_string(), self.details())
    }
}

/// `match` arms for each listed variant, whatever its shape.
macro_rules! codes {
    ($value:expr, $ty:ident, [$($variant:ident),* $(,)?]) => {
        match $value {
            $($ty::$variant { .. } => stringify!($variant),)*
            _ => "Unknown",
        }
    };
}

impl Coded for PcaError {
    fn code(&self) -> &'static str {
        codes!(
            self,
            PcaError,
            [
                Interrupted,
                InvalidShape,
                InvalidComponents,
                NonFiniteInput,
                FeatureMismatch,
                NumericalOverflow,
                NoConvergence,
            ]
        )
    }
    fn details(&self) -> Option<js_sys::Object> {
        match self {
            PcaError::FeatureMismatch { expected, got } => Some(mismatch(*expected, *got)),
            _ => None,
        }
    }
}

impl Coded for SvdError {
    fn code(&self) -> &'static str {
        codes!(
            self,
            SvdError,
            [
                Interrupted,
                InvalidShape,
                InvalidComponents,
                NonFiniteInput,
                FeatureMismatch,
                NumericalOverflow,
                NoConvergence,
            ]
        )
    }
    fn details(&self) -> Option<js_sys::Object> {
        match self {
            SvdError::FeatureMismatch { expected, got } => Some(mismatch(*expected, *got)),
            _ => None,
        }
    }
}

impl Coded for KernelPcaError {
    fn code(&self) -> &'static str {
        codes!(
            self,
            KernelPcaError,
            [
                Interrupted,
                InvalidShape,
                InvalidComponents,
                InvalidKernel,
                NonFiniteInput,
                FeatureMismatch,
                NumericalOverflow,
                NoConvergence,
                IndefiniteKernel,
            ]
        )
    }
    fn details(&self) -> Option<js_sys::Object> {
        match self {
            KernelPcaError::FeatureMismatch { expected, got } => Some(mismatch(*expected, *got)),
            _ => None,
        }
    }
}

impl Coded for PpcaError {
    fn code(&self) -> &'static str {
        codes!(
            self,
            PpcaError,
            [
                Interrupted,
                InvalidShape,
                InvalidComponents,
                InvalidOptimization,
                NonFiniteInput,
                FeatureMismatch,
                NumericalOverflow,
                NotPositiveDefinite,
                NoConvergence,
            ]
        )
    }
    fn details(&self) -> Option<js_sys::Object> {
        match self {
            PpcaError::FeatureMismatch { expected, got } => Some(mismatch(*expected, *got)),
            _ => None,
        }
    }
}

impl Coded for MdsError {
    fn code(&self) -> &'static str {
        codes!(
            self,
            MdsError,
            [
                Interrupted,
                EmptyInput,
                ZeroFeatures,
                InvalidComponents,
                NonSquareDistances,
                NonFiniteInput,
                InvalidDistances,
                NumericalOverflow,
                NoConvergence,
            ]
        )
    }
}

impl Coded for ManifoldError {
    fn code(&self) -> &'static str {
        codes!(
            self,
            ManifoldError,
            [
                Interrupted,
                InvalidShape,
                InvalidNeighbors,
                InvalidComponents,
                NonFiniteInput,
                InvalidAffinity,
                DisconnectedGraph,
                NumericalOverflow,
                NoConvergence,
                FeatureMismatch,
                Mds,
            ]
        )
    }
    fn details(&self) -> Option<js_sys::Object> {
        match self {
            ManifoldError::FeatureMismatch { expected, got } => Some(mismatch(*expected, *got)),
            _ => None,
        }
    }
}

impl Coded for PacmapError {
    fn code(&self) -> &'static str {
        codes!(
            self,
            PacmapError,
            [
                Interrupted,
                InvalidShape,
                InvalidDimensions,
                NonFiniteInput,
                InvalidRatio,
                InvalidLearningRate,
                InvalidIterations,
                NumericalOverflow,
                NoConvergence,
            ]
        )
    }
}

impl Coded for TsneError {
    fn code(&self) -> &'static str {
        codes!(
            self,
            TsneError,
            [
                Interrupted,
                EmptyInput,
                ZeroFeatures,
                InvalidComponents,
                InvalidPerplexity,
                PerplexityTooLarge,
                InvalidLearningRate,
                InvalidEarlyExaggeration,
                NonFiniteInput,
                NumericalOverflow,
                InvalidInitialEmbedding,
                NonFiniteInitialEmbedding,
            ]
        )
    }
}

impl Coded for UmapError {
    fn code(&self) -> &'static str {
        codes!(
            self,
            UmapError,
            [
                Interrupted,
                EmptyInput,
                ZeroFeatures,
                InvalidNeighbors,
                TooManyNeighbors,
                InvalidComponents,
                InvalidMinDist,
                InvalidSpread,
                MinDistAboveSpread,
                InvalidLearningRate,
                NonFiniteInput,
                NumericalOverflow,
                FeatureMismatch,
            ]
        )
    }
    fn details(&self) -> Option<js_sys::Object> {
        match self {
            UmapError::FeatureMismatch { expected, got } => Some(mismatch(*expected, *got)),
            _ => None,
        }
    }
}

impl Coded for HdbscanError {
    fn code(&self) -> &'static str {
        codes!(
            self,
            HdbscanError,
            [
                Interrupted,
                EmptyInput,
                InvalidMinClusterSize,
                InvalidMinSamples,
                MinSamplesTooLarge,
                InvalidEpsilon,
                NonFiniteInput,
            ]
        )
    }
}

impl Coded for ClusterError {
    fn code(&self) -> &'static str {
        codes!(
            self,
            ClusterError,
            [
                Interrupted,
                InvalidInput,
                NonFiniteInput,
                InvalidParameter,
                FeatureMismatch,
                NumericalOverflow,
                NumericalError,
            ]
        )
    }
    fn details(&self) -> Option<js_sys::Object> {
        match self {
            ClusterError::FeatureMismatch { expected, got } => Some(mismatch(*expected, *got)),
            _ => None,
        }
    }
}
