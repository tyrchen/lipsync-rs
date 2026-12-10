//! Native macOS Apple Vision / Core ML 76-point face landmark detection for `lipsync-rs`.
//!
//! Runs directly on Apple Neural Engine / GPU via `VNDetectFaceLandmarksRequest` (constellation
//! 76-point, revision 3) with zero external ONNX or Python dependencies.
//!
//! # Examples
//!
//! ```rust
//! use lipsync_rs_coreml_face::CoreMlFaceDetector;
//!
//! let detector = CoreMlFaceDetector::new();
//! let blank = vec![0_u8; 64 * 64 * 3];
//! assert!(detector.detect_rgb(&blank, 64, 64).is_ok());
//! ```

pub mod error;
pub mod gfpgan;
pub mod vision;

pub use error::{FaceDetectError, Result};
pub use gfpgan::{GFPGAN_SIZE, GfpganCoreMlEnhancer};
pub use vision::{CoreMlFaceDetector, FaceLandmarks};
