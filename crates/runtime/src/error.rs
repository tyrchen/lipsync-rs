//! Error types for `lipsync-rs-runtime`.

use std::path::PathBuf;

use thiserror::Error;

/// Result alias for `lipsync-rs-runtime`.
pub type Result<T> = std::result::Result<T, RuntimeError>;

/// Errors raised during Apple Silicon runtime initialization or NAX gating.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum RuntimeError {
    /// Underlying MLX C++/Metal runtime error.
    #[error("MLX runtime error: {0}")]
    Mlx(#[from] mlx_rs::error::Exception),

    /// Failed to locate or read `mlx.metallib` during startup NAX audit.
    #[error("failed to read mlx.metallib at {path}: {source}")]
    MetallibIo {
        /// Path attempted for `mlx.metallib`.
        path: PathBuf,
        /// Underlying OS I/O error.
        #[source]
        source: std::io::Error,
    },

    /// Host is M5+ (NAX-capable) and strict policy rejected a non-NAX `mlx.metallib`.
    #[error(
        "host `{chip}` supports M5 NAX, but active mlx.metallib ({metallib_path:?}) lacks `{}` \
         kernels; rebuild with MACOSX_DEPLOYMENT_TARGET=26.2",
        crate::nax::NAX_GEMM_SYMBOL
    )]
    NaxMissing {
        /// Detected chip brand string.
        chip: String,
        /// Path of the audited `mlx.metallib`, if located.
        metallib_path: Option<PathBuf>,
    },
}
