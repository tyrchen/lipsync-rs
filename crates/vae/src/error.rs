//! Error types for the shared SD 1.5 AutoencoderKL (`sd-vae-ft-mse`).

use thiserror::Error;

/// Result alias for `lipsync-rs-vae`.
pub type Result<T> = std::result::Result<T, VaeError>;

/// Errors emitted while loading or executing [`crate::AutoencoderKl`].
#[derive(Debug, Error)]
pub enum VaeError {
    /// Failed to load safetensors weights.
    #[error("failed to load VAE weights: {0}")]
    Loader(#[from] lipsync_rs_loader::LoaderError),

    /// Missing a required weight tensor in the loaded state dictionary.
    #[error("missing required VAE weight tensor `{key}`")]
    MissingWeight {
        /// Fully-qualified tensor key.
        key: String,
    },

    /// Input tensor had an invalid shape or parameter.
    #[error("invalid VAE input: {reason}")]
    InvalidInput {
        /// Human-readable description of the shape or parameter violation.
        reason: String,
    },

    /// Fused Metal kernel invocation failed.
    #[error("fused kernel error in VAE: {0}")]
    Kernel(#[from] lipsync_rs_kernels::KernelError),

    /// Underlying MLX array or op error.
    #[error("MLX operation failed in VAE: {0}")]
    Mlx(#[from] mlx_rs::error::Exception),
}
