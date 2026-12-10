//! Error types for `lipsync-rs-core`.

use std::path::PathBuf;

use thiserror::Error;

/// Result alias for `lipsync-rs-core` operations.
pub type Result<T> = std::result::Result<T, CoreError>;

/// Domain validation and `.avatar` snapshot errors.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum CoreError {
    /// An engine resolution does not match the model checkpoint's trained resolution.
    #[error("invalid resolution {got}px for engine {engine:?}; expected {expected}px")]
    InvalidResolution {
        /// Selected lip-sync engine.
        engine: &'static str,
        /// Requested resolution.
        got: u32,
        /// Required native resolution.
        expected: u32,
    },

    /// Inference step count is outside the permitted range.
    #[error("invalid inference steps {steps} for engine {engine}; valid range is {min}..={max}")]
    InvalidSteps {
        /// Selected engine name.
        engine: &'static str,
        /// Requested steps.
        steps: u32,
        /// Minimum allowed steps.
        min: u32,
        /// Maximum allowed steps.
        max: u32,
    },

    /// A numeric parameter (e.g., guidance scale or CAS strength) is out of range or non-finite.
    #[error("parameter `{name}` value {value} is out of valid range {range}")]
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Invalid numeric value.
        value: f32,
        /// Human-readable range description.
        range: &'static str,
    },

    /// Dynamic CFG early step count exceeds total inference steps.
    #[error("dynamic CFG early_steps ({early_steps}) must be <= total steps ({total_steps})")]
    InvalidDynamicCfg {
        /// Number of early CFG steps.
        early_steps: u32,
        /// Total denoising steps.
        total_steps: u32,
    },

    /// `.avatar` snapshot directory or required asset is missing or malformed.
    #[error("invalid .avatar snapshot at {path}: {reason}")]
    InvalidAvatarSnapshot {
        /// Snapshot root path.
        path: PathBuf,
        /// Detailed reason.
        reason: String,
    },

    /// `.avatar` manifest format version is unsupported.
    #[error("unsupported .avatar format version {got} (supported: {supported})")]
    UnsupportedAvatarVersion {
        /// Version found on disk.
        got: u32,
        /// Supported version.
        supported: u32,
    },

    /// Filesystem I/O failure while reading or writing snapshot metadata.
    #[error("I/O error accessing {path}: {source}")]
    Io {
        /// Path involved in the failed I/O operation.
        path: PathBuf,
        /// Underlying OS error.
        #[source]
        source: std::io::Error,
    },

    /// JSON deserialization failure for manifest or config.
    #[error("failed to parse JSON at {path}: {source}")]
    Json {
        /// Path of the JSON file.
        path: PathBuf,
        /// Underlying serde JSON error.
        #[source]
        source: serde_json::Error,
    },
}
