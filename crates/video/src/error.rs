//! Error types for video I/O, avatar preparation, and GPU compositing.

use std::path::PathBuf;

use thiserror::Error;

/// Result alias for `lipsync-rs-video`.
pub type Result<T> = std::result::Result<T, VideoError>;

/// Errors returned by `lipsync-rs-video`.
#[derive(Debug, Error)]
pub enum VideoError {
    /// Filesystem I/O failure.
    #[error("video I/O error at `{path}`: {source}")]
    Io {
        /// Associated file or directory path.
        path: PathBuf,
        /// Underlying OS error.
        source: std::io::Error,
    },

    /// External `ffmpeg` or `ffprobe` invocation failed.
    #[error("{tool} failed: {message}")]
    Ffmpeg {
        /// Tool name (`ffmpeg` or `ffprobe`).
        tool: &'static str,
        /// Captured stderr or failure reason.
        message: String,
    },

    /// Native Apple Core ML / Vision face detection failed.
    #[error("Core ML face detection error: {0}")]
    FaceDetect(#[from] lipsync_rs_coreml_face::FaceDetectError),

    /// No face was detected in any frame of the source video.
    #[error("no face detected in source video `{path}`")]
    NoFaceDetected {
        /// Input video path.
        path: PathBuf,
    },

    /// Avatar snapshot directory is missing required files or metadata.
    #[error("invalid avatar snapshot `{path}`: {reason}")]
    InvalidAvatar {
        /// Snapshot directory path.
        path: PathBuf,
        /// Validation failure description.
        reason: String,
    },

    /// JSON serialization or parsing error.
    #[error("avatar manifest JSON error: {0}")]
    Json(#[from] serde_json::Error),

    /// Safetensors serialization error.
    #[error("safetensors error: {0}")]
    Safetensors(#[from] safetensors::SafeTensorError),

    /// Shared VAE error during avatar pre-encoding.
    #[error("VAE error during avatar preparation: {0}")]
    Vae(#[from] lipsync_rs_vae::VaeError),

    /// Fused Metal compositor kernel error.
    #[error("GPU compositor kernel error: {0}")]
    Kernel(#[from] lipsync_rs_kernels::KernelError),

    /// MLX array or I/O error.
    #[error("MLX operation failed: {0}")]
    Mlx(#[from] mlx_rs::error::Exception),

    /// MLX safetensors file load error.
    #[error("MLX safetensors I/O error: {0}")]
    MlxIo(#[from] mlx_rs::error::IoError),
}
