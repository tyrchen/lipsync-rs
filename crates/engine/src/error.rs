//! Error types for the unified [`crate::LipSyncEngine`] facade.

use std::path::PathBuf;

use thiserror::Error;

/// Result alias for `lipsync-rs-engine`.
pub type Result<T> = std::result::Result<T, EngineError>;

/// Errors emitted by [`crate::LipSyncEngine`].
#[derive(Debug, Error)]
pub enum EngineError {
    /// Core domain validation error.
    #[error("configuration error: {0}")]
    Core(#[from] lipsync_rs_core::CoreError),

    /// Runtime hardware / NAX initialization error.
    #[error("runtime error: {0}")]
    Runtime(#[from] lipsync_rs_runtime::RuntimeError),

    /// Model weight discovery or loading error.
    #[error("model loader error: {0}")]
    Loader(#[from] lipsync_rs_loader::LoaderError),

    /// Requested engine weights were not configured or found on disk.
    #[error("weights not configured for {engine}: expected `{expected}`")]
    MissingModelWeights {
        /// Human-readable engine name.
        engine: &'static str,
        /// Missing file or directory path.
        expected: PathBuf,
    },

    /// Audio loading or Whisper encoding error.
    #[error("audio error: {0}")]
    Audio(#[from] lipsync_rs_audio::AudioError),

    /// Shared VAE error.
    #[error("VAE error: {0}")]
    Vae(#[from] lipsync_rs_vae::VaeError),

    /// MuseTalk 1.5 V2 engine error.
    #[error("MuseTalk 1.5 error: {0}")]
    MuseTalk(#[from] lipsync_rs_musetalk::MuseTalkError),

    /// LatentSync 1.6 engine error.
    #[error("LatentSync 1.6 error: {0}")]
    LatentSync(#[from] lipsync_rs_latentsync::LatentSyncError),

    /// Native Core ML GFPGAN enhancer error.
    #[error("Core ML face enhancer error: {0}")]
    CoreMl(#[from] lipsync_rs_coreml_face::FaceDetectError),

    /// Avatar snapshot or VideoToolbox I/O error.
    #[error("video/avatar error: {0}")]
    Video(#[from] lipsync_rs_video::VideoError),

    /// Underlying MLX array operation error.
    #[error("MLX operation failed: {0}")]
    Mlx(#[from] mlx_rs::error::Exception),
}
