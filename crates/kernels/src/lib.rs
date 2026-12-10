//! Custom Apple Silicon Metal Shading Language (MSL) fused kernels for `lipsync-rs`.
//!
//! This crate is the isolated `unsafe` boundary for [`mlx_rs::fast::MetalKernel::apply`].
//! All shape, channel-divisibility, and dtype invariants are validated in safe Rust prior
//! to dispatching Metal kernels.

pub mod error;
pub mod group_norm;
pub mod video_blend;

pub use error::{KernelError, Result};
pub use group_norm::{GroupNormEps, fused_group_norm_32_nhwc, fused_group_norm_32_silu_nhwc};
pub use video_blend::{PipKernelMode, warp_affine_jaw_cas_pip_rgba};
