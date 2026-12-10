//! Core domain types and validation invariants for `lipsync-rs` (`clade:RFC-87`).
//!
//! This crate has zero GPU or FFI dependencies and stays `#![forbid(unsafe_code)]`,
//! allowing external applications (such as Motif or custom video pipelines) to inspect
//! `.avatar` snapshots and construct validated render configurations cleanly.

#![forbid(unsafe_code)]

/// Crate version derived from `Cargo.toml`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub mod avatar;
pub mod engine;
pub mod error;
pub mod pip;

pub use avatar::{
    AVATAR_FORMAT_VERSION, AffineMatrix2x3, AvatarManifest, AvatarSnapshot, FaceBox, PingPongIndex,
};
pub use engine::{
    EngineKind, EnhanceMode, GuidanceSchedule, MaskMode, ModelLicense, ReferenceFramePolicy,
    RenderConfig, SamplerKind,
};
pub use error::{CoreError, Result};
pub use pip::{OutputSpec, PipLayout, VideoCodec};
