//! Core ML avatar preparation, affine geometry, feathered jaw masking, GPU Metal compositing,
//! and macOS VideoToolbox hardware encoding for `lipsync-rs`.
//!
//! # Examples
//!
//! ```rust
//! use std::num::NonZeroU32;
//! use lipsync_rs_core::PipLayout;
//! use lipsync_rs_video::output_dimensions;
//!
//! let (w, h) = output_dimensions(
//!     1080,
//!     1920,
//!     PipLayout::Circle { diameter: NonZeroU32::new(320).expect("non-zero") },
//! );
//! assert_eq!((w, h), (320, 320));
//! ```

#![forbid(unsafe_code)]

pub mod avatar_store;
pub mod compositor;
pub mod error;
pub mod geometry;
pub mod media;

pub use avatar_store::{
    AnchorPose, LatentSyncAvatarCache, LoadedAvatar, PrepareAvatarOptions, prepare_avatar,
};
pub use compositor::{
    compose_frame_rgba, compose_frame_rgba_array, output_dimensions, upscale_mask_2x_f16,
};
pub use error::{Result, VideoError};
pub use geometry::{
    CANONICAL_3PT_LS_420X560, CANONICAL_5PT_256, estimate_similarity_2d, latentsync_keep_mask,
    latentsync_keep_mask_512, latentsync_mask_latent_64, latentsync_paste_mask,
    rasterize_compact_mouth_mask, rasterize_jaw_mask, remove_glasses_blue_glare_rgb24,
    resize_mask_bilinear, resize_rgb_bilinear, scale_affine_out,
};
pub use media::{VideoMeta, VideoWriter, decode_video_rgb24, probe_video};
