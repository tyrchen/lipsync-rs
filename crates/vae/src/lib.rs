//! Shared SD 1.5 `AutoencoderKL` (`stabilityai/sd-vae-ft-mse`) for `lipsync-rs`.
//!
//! Both MuseTalk 1.5 and LatentSync 1.6 operate in the exact same `sd-vae-ft-mse` latent space
//! (`scaling_factor = 0.18215`, `GroupNorm eps = 1e-6`). Loading one [`AutoencoderKl`] instance
//! lets both engines share the 159.6 MiB FP16 VAE weights with zero duplication.
//!
//! # Examples
//!
//! ```rust
//! use lipsync_rs_vae::{DEFAULT_MICRO_BATCH_256, DEFAULT_MICRO_BATCH_512, VAE_SCALING_FACTOR};
//!
//! assert!((VAE_SCALING_FACTOR - 0.18215).abs() < 1e-6);
//! assert_eq!(DEFAULT_MICRO_BATCH_256, 4);
//! assert_eq!(DEFAULT_MICRO_BATCH_512, 2);
//! ```

#![forbid(unsafe_code)]

pub mod error;
pub mod vae;

pub use error::{Result, VaeError};
pub use vae::{
    AutoencoderKl, DEFAULT_MICRO_BATCH_256, DEFAULT_MICRO_BATCH_512, VAE_SCALING_FACTOR,
};
