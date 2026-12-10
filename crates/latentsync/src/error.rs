//! Error types for the LatentSync 1.6 3D diffusion engine (`lipsync-rs-latentsync`).

use thiserror::Error;

/// Result alias for `lipsync-rs-latentsync`.
pub type Result<T> = std::result::Result<T, LatentSyncError>;

/// Errors emitted while loading or running LatentSync 1.6.
#[derive(Debug, Error)]
pub enum LatentSyncError {
    /// Failed to load safetensors weights.
    #[error("failed to load LatentSync weights: {0}")]
    Loader(#[from] lipsync_rs_loader::LoaderError),

    /// Missing a required weight tensor in `latentsync_unet_mlx.safetensors`.
    #[error("missing required LatentSync 3D U-Net weight tensor `{key}`")]
    MissingWeight {
        /// Fully-qualified tensor key.
        key: String,
    },

    /// Invalid shape or sampling parameter.
    #[error("invalid LatentSync input: {reason}")]
    InvalidInput {
        /// Description of the violated precondition.
        reason: String,
    },

    /// Fused Metal kernel invocation failed.
    #[error("fused kernel error in LatentSync: {0}")]
    Kernel(#[from] lipsync_rs_kernels::KernelError),

    /// Shared Whisper audio encoder failed.
    #[error("audio encoder error in LatentSync: {0}")]
    Audio(#[from] lipsync_rs_audio::AudioError),

    /// Shared SD 1.5 VAE failed.
    #[error("VAE error in LatentSync: {0}")]
    Vae(#[from] lipsync_rs_vae::VaeError),

    /// Underlying MLX array operation failed.
    #[error("MLX operation failed in LatentSync: {0}")]
    Mlx(#[from] mlx_rs::error::Exception),
}
