//! Error types for native Apple Core ML / Vision face detection.

use thiserror::Error;

/// Result alias for `lipsync-rs-coreml-face`.
pub type Result<T> = std::result::Result<T, FaceDetectError>;

/// Errors returned by [`crate::CoreMlFaceDetector`].
#[derive(Debug, Error)]
pub enum FaceDetectError {
    /// Input RGB buffer dimensions did not match `width * height * 3`.
    #[error(
        "invalid RGB frame buffer: expected {expected} bytes ({width}x{height}x3), got {actual}"
    )]
    InvalidBuffer {
        /// Frame width in pixels.
        width: u32,
        /// Frame height in pixels.
        height: u32,
        /// Expected byte length.
        expected: usize,
        /// Actual byte length.
        actual: usize,
    },

    /// CoreGraphics failed to construct a `CGImage` from the pixel buffer.
    #[error("failed to create CGImage for Vision face detection")]
    CgImageCreate,

    /// Apple Vision / Core ML failed to execute `VNDetectFaceLandmarksRequest`.
    #[error("Vision Core ML face landmark request failed: {message}")]
    VisionRequest {
        /// Localized error description from `NSError`.
        message: String,
    },

    /// Core ML model load, compile, or prediction error (e.g., GFPGAN 512px enhancer).
    #[error("Core ML inference error: {message}")]
    CoreMl {
        /// Human-readable error message from Core ML.
        message: String,
    },
}
