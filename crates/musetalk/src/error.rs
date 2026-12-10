//! Error types for the MuseTalk 1.5 V2 engine (`lipsync-rs-musetalk`).

use thiserror::Error;

/// Result alias for `lipsync-rs-musetalk`.
pub type Result<T> = std::result::Result<T, MuseTalkError>;

/// Errors emitted while loading or running the MuseTalk 1.5 V2 U-Net and pipeline.
#[derive(Debug, Error)]
pub enum MuseTalkError {
    /// Failed to load safetensors weights.
    #[error("failed to load MuseTalk weights: {0}")]
    Loader(#[from] lipsync_rs_loader::LoaderError),

    /// Required weight tensor was missing from the checkpoint.
    #[error("missing required MuseTalk UNet weight tensor `{key}`")]
    MissingWeight {
        /// Fully-qualified diffusers tensor key.
        key: String,
    },

    /// Input tensor had an unexpected shape, dtype, or batch length.
    #[error("invalid MuseTalk input: {reason}")]
    InvalidInput {
        /// Description of the violated precondition.
        reason: String,
    },

    /// Fused Metal kernel invocation failed.
    #[error("fused kernel error in MuseTalk: {0}")]
    Kernel(#[from] lipsync_rs_kernels::KernelError),

    /// Shared Whisper audio encoder failed.
    #[error("audio encoder error in MuseTalk: {0}")]
    Audio(#[from] lipsync_rs_audio::AudioError),

    /// Shared SD 1.5 VAE failed.
    #[error("VAE error in MuseTalk: {0}")]
    Vae(#[from] lipsync_rs_vae::VaeError),

    /// Underlying MLX array operation failed.
    #[error("MLX operation failed in MuseTalk: {0}")]
    Mlx(#[from] mlx_rs::error::Exception),
}
