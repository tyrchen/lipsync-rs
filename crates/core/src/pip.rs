//! Picture-in-Picture (PiP) overlay geometry and VideoToolbox output specifications.

use std::num::NonZeroU32;

use serde::{Deserialize, Serialize};

/// Output framing and alpha-mask shape for rendered talking-head video.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", tag = "shape")]
#[non_exhaustive]
pub enum PipLayout {
    /// Preserve the original source video dimensions without cropping.
    #[default]
    FullFrame,
    /// Circular PiP overlay cropped around the tracked face center with anti-aliased alpha edge.
    Circle {
        /// Output square diameter in pixels (e.g., `280` or `320`).
        diameter: NonZeroU32,
    },
    /// Rounded-rectangle PiP overlay cropped around the face with anti-aliased corner alpha.
    RoundedRect {
        /// Output width in pixels.
        width: NonZeroU32,
        /// Output height in pixels.
        height: NonZeroU32,
        /// Corner radius in pixels.
        radius: u32,
    },
}

/// Hardware-accelerated video codec emitted via macOS VideoToolbox.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub enum VideoCodec {
    /// Standard H.264 (`avc1`, opaque).
    #[default]
    H264,
    /// Standard HEVC (`hvc1`, opaque).
    Hevc,
    /// HEVC with Alpha channel (`.mov`, compact transparent PiP for Motif / Final Cut / Safari).
    HevcAlpha,
    /// Apple ProRes 4444 with lossless-grade alpha channel (`.mov`, editing/compositing master).
    ProRes4444,
}

impl VideoCodec {
    /// Returns `true` when the codec preserves an RGBA alpha channel.
    #[must_use]
    pub const fn supports_alpha(self) -> bool {
        matches!(self, Self::HevcAlpha | Self::ProRes4444)
    }

    /// Preferred file container extension for this codec.
    #[must_use]
    pub const fn default_extension(self) -> &'static str {
        match self {
            Self::H264 | Self::Hevc => "mp4",
            Self::HevcAlpha | Self::ProRes4444 => "mov",
        }
    }
}

/// Combined framing and encoding specification for a render job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct OutputSpec {
    /// Framing and alpha-mask shape.
    pub layout: PipLayout,
    /// Output video codec.
    pub codec: VideoCodec,
}

impl OutputSpec {
    /// Creates an output specification for an explicit `layout` and `codec`.
    #[must_use]
    pub const fn new(layout: PipLayout, codec: VideoCodec) -> Self {
        Self { layout, codec }
    }

    /// Builds a transparent circular PiP preset encoded with HEVC with Alpha.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::num::NonZeroU32;
    /// use lipsync_rs_core::{OutputSpec, VideoCodec};
    ///
    /// let spec = OutputSpec::circle_pip_alpha(NonZeroU32::new(320).unwrap());
    /// assert!(spec.codec.supports_alpha());
    /// assert_eq!(spec.codec, VideoCodec::HevcAlpha);
    /// ```
    #[must_use]
    pub const fn circle_pip_alpha(diameter: NonZeroU32) -> Self {
        Self {
            layout: PipLayout::Circle { diameter },
            codec: VideoCodec::HevcAlpha,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_report_alpha_support_and_extension() {
        assert!(!VideoCodec::H264.supports_alpha());
        assert_eq!(VideoCodec::H264.default_extension(), "mp4");
        assert!(VideoCodec::HevcAlpha.supports_alpha());
        assert_eq!(VideoCodec::HevcAlpha.default_extension(), "mov");
        assert!(VideoCodec::ProRes4444.supports_alpha());
        assert_eq!(VideoCodec::ProRes4444.default_extension(), "mov");
    }
}
