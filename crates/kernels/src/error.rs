//! Error types for `lipsync-rs-kernels`.

use thiserror::Error;

/// Result alias for custom Metal kernel operations.
pub type Result<T> = std::result::Result<T, KernelError>;

/// Errors raised when validating inputs or invoking custom MSL kernels.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum KernelError {
    /// Input tensor shape, dtype, or parameter invariant was violated before GPU dispatch.
    #[error("invalid arguments for kernel `{kernel}`: {reason}")]
    InvalidArgs {
        /// Metal kernel identifier.
        kernel: &'static str,
        /// Human-readable reason.
        reason: String,
    },

    /// Underlying MLX / Metal kernel compilation or execution failure.
    #[error("MLX Metal kernel `{kernel}` failed: {source}")]
    Mlx {
        /// Metal kernel identifier.
        kernel: &'static str,
        /// Underlying MLX exception.
        #[source]
        source: mlx_rs::error::Exception,
    },
}
