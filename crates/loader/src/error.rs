//! Error types for `lipsync-rs-loader`.

use std::path::PathBuf;

use thiserror::Error;

/// Result alias for `lipsync-rs-loader`.
pub type Result<T> = std::result::Result<T, LoaderError>;

/// Errors raised during weight discovery, header parsing, or load-time transformation.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum LoaderError {
    /// Filesystem I/O failure.
    #[error("I/O error accessing {path}: {source}")]
    Io {
        /// Path involved in the failure.
        path: PathBuf,
        /// Underlying OS error.
        #[source]
        source: std::io::Error,
    },

    /// Malformed safetensors header or unsupported header length.
    #[error("invalid safetensors file {path}: {reason}")]
    InvalidSafetensors {
        /// File path.
        path: PathBuf,
        /// Detailed validation message.
        reason: String,
    },

    /// Tensor shape did not match the expected layout during pre-alignment.
    #[error("unexpected shape {got:?} for tensor `{key}` (expected {expected})")]
    UnexpectedTensorShape {
        /// Tensor key in the checkpoint.
        key: String,
        /// Observed shape.
        got: Vec<usize>,
        /// Human-readable expected shape.
        expected: &'static str,
    },

    /// Underlying MLX array loading or conversion error.
    #[error("MLX tensor error while loading {path}: {source}")]
    Mlx {
        /// Safetensors file path.
        path: PathBuf,
        /// Underlying MLX exception.
        #[source]
        source: mlx_rs::error::Exception,
    },

    /// Underlying MLX safetensors file I/O error.
    #[error("MLX safetensors I/O error while loading {path}: {source}")]
    MlxIo {
        /// Safetensors file path.
        path: PathBuf,
        /// Underlying MLX I/O error.
        #[source]
        source: mlx_rs::error::IoError,
    },

    /// Hugging Face Hub download or cache resolution error.
    #[error("Hugging Face Hub error for repo `{repo}`: {message}")]
    Hub {
        /// Repository identifier.
        repo: String,
        /// Error detail.
        message: String,
    },
}
