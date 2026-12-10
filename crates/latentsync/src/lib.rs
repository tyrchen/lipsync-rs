//! LatentSync 1.6 512px 3D U-Net diffusion lip-sync engine for `lipsync-rs`.
//!
//! Runs in strict FP16 NHWC with L0 `head_dim 40 -> 64` pre-aligned FlashAttention NAX,
//! strictly FP16 AnimateDiff temporal positional encodings, Dynamic CFG scheduling, and
//! deterministic `DDIM` / `DPM-Solver++` samplers (`clade:RES-176`).
//!
//! # Examples
//!
//! ```rust
//! use lipsync_rs_latentsync::{DEFAULT_CHUNK_FRAMES, LatentSyncSampleConfig};
//!
//! let cfg = LatentSyncSampleConfig::default();
//! assert_eq!(DEFAULT_CHUNK_FRAMES, 16);
//! assert_eq!(cfg.num_steps, 12);
//! assert_eq!(cfg.deepcache_interval, 3);
//! ```

#![forbid(unsafe_code)]

pub mod error;
pub mod pipeline;
pub mod sampler;
pub mod unet3d;

pub use error::{LatentSyncError, Result};
pub use pipeline::{DEFAULT_CHUNK_FRAMES, LatentSyncPipeline, LatentSyncSampleConfig};
pub use sampler::{DiffusionSampler, guidance_scale_for_step};
pub use unet3d::{DeepCacheState, LatentSyncUnet3d};
