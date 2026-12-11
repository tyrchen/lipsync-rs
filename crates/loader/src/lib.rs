//! Model repository manifests, safetensors inspection, and load-time weight optimization.
//!
//! Implements three empirically validated rules from `clade:RES-176`:
//! 1. **Training-artifact pruning**: skips 4.3 GB of non-inference LatentSync files
//!    (`stable_syncnet.pt`, `auxiliary/*`).
//! 2. **Strict FP16 enforcement**: prevents silent FP32 upcast bugs (such as FP32 positional
//!    encoding buffers) that degrade M5 Pro throughput by ~3x.
//! 3. **SD 1.5 L0 `head_dim` `40 -> 64` pre-alignment**: zero-pads L0 `attn1` projection weights at
//!    load time so `scaled_dot_product_attention` hits MLX's FlashAttention NAX kernel (4.44x
//!    faster L0 SDPA, 88% lower peak memory vs PyTorch MPS, mathematically exact).

#![forbid(unsafe_code)]

pub mod error;
pub mod hub;
pub mod inspect;
pub mod manifest;
pub mod prealign;

pub use error::{LoaderError, Result};
pub use hub::{
    DownloadProgress, DownloadProgressSnapshot, install_asset_into, resolve_asset_files,
    resolve_repo_files,
};
pub use inspect::{SafetensorsSummary, TensorMeta, inspect_safetensors_header};
pub use manifest::{AssetRepoSpec, ModelAsset, ModelRepoSpec, asset_spec_for, repo_spec_for};
pub use prealign::{
    L0_HEAD_DIM_ORIG, L0_HEAD_DIM_PADDED, L0_NUM_HEADS, LoadStats, is_l0_self_attn_weight,
    load_mlx_safetensors_fp16, pad_head_dim_in_matrix_f16, pad_head_dim_out_matrix_f16,
};
