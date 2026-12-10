//! MuseTalk 1.5 V2 real-time 256px lip-sync engine for `lipsync-rs`.
//!
//! Runs in strict FP16 NHWC with fused 32-group `GroupNorm + SiLU` Metal kernels and L0
//! `head_dim 40 -> 64` pre-aligned FlashAttention NAX (`clade:RES-176`).
//!
//! # Examples
//!
//! ```rust
//! use lipsync_rs_musetalk::DEFAULT_UNET_BATCH_SIZE;
//!
//! assert_eq!(DEFAULT_UNET_BATCH_SIZE, 8);
//! ```

#![forbid(unsafe_code)]

pub mod error;
pub mod gfpgan;
pub mod pipeline;
pub mod unet;

pub use error::{MuseTalkError, Result};
pub use gfpgan::{DEFAULT_GFPGAN_BATCH_SIZE, GfpganMlxEnhancer};
pub use pipeline::{DEFAULT_UNET_BATCH_SIZE, MuseTalkPipeline};
pub use unet::MuseTalkUnet2d;
