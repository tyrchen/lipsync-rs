//! Error types for `lipsync-rs-audio`.

use std::path::PathBuf;

use thiserror::Error;

/// Result alias for `lipsync-rs-audio`.
pub type Result<T> = std::result::Result<T, AudioError>;

/// Errors raised during WAV decoding, mel spectrogram extraction, or Whisper encoding.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum AudioError {
    /// Failed to read or decode a WAV file.
    #[error("WAV error for {path}: {message}")]
    Wav {
        /// Audio file path.
        path: PathBuf,
        /// Underlying decode detail.
        message: String,
    },

    /// Audio input is empty or invalid.
    #[error("invalid audio input: {0}")]
    InvalidAudio(String),

    /// Required weight tensor missing from `whisper_encoder.safetensors`.
    #[error("missing Whisper encoder weight tensor `{0}`")]
    MissingWeight(String),

    /// Weight loader failure.
    #[error("weight load error: {0}")]
    Loader(#[from] lipsync_rs_loader::LoaderError),

    /// Underlying MLX array computation error.
    #[error("MLX audio op failed: {0}")]
    Mlx(#[from] mlx_rs::error::Exception),
}
