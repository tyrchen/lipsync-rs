//! Unified Apple Silicon lip-sync engine facade (`lipsync-rs-engine`).
//!
//! External Rust applications can depend on `lipsync-rs-engine` alone to prepare `.avatar`
//! snapshots with native Core ML and render full-frame or transparent circular/rounded-rect
//! PiP talking-head videos using either **MuseTalk 1.5 V2** or **LatentSync 1.6**.
//!
//! # Examples
//!
//! ```rust
//! use std::path::Path;
//! use lipsync_rs_engine::ModelPaths;
//!
//! let paths = ModelPaths::discover(Path::new("/tmp/models"));
//! assert!(paths.vae_safetensors.ends_with("vae.safetensors"));
//! ```

#![forbid(unsafe_code)]

pub mod engine;
pub mod error;

pub use engine::{LipSyncEngine, ModelPaths, RenderStats};
pub use error::{EngineError, Result};
pub use lipsync_rs_core::{
    AvatarManifest, EngineKind, EnhanceMode, GuidanceSchedule, MaskMode, OutputSpec, PipLayout,
    ReferenceFramePolicy, RenderConfig, SamplerKind, VideoCodec,
};
pub use lipsync_rs_runtime::NaxPolicy;
pub use lipsync_rs_video::PrepareAvatarOptions;
