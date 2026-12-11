//! Load-time FP16 enforcement and SD 1.5 L0 `head_dim 40 -> 64` zero-padding pre-alignment.
//!
//! `clade:RES-176` §4 proved that MLX's FlashAttention NAX kernel is specialized for
//! `head_dim in {64, 80, 128}` and falls back to an O(N^2) materialized path for SD 1.5's
//! L0 `head_dim = 40` (`C=320, heads=8`). Zero-padding each head from `40 -> 64` at weight
//! load time yields a 4.44x speedup on L0 SDPA and cuts 512px peak memory by 45-88% with
//! mathematically identical outputs.

use std::{collections::HashMap, path::Path};

use half::f16;
use mlx_rs::{Array, Dtype};
use serde::{Deserialize, Serialize};
use tracing::debug;

use crate::error::{LoaderError, Result};

/// Number of attention heads in SD 1.5 L0 (`C = 320`).
pub const L0_NUM_HEADS: usize = 8;
/// Native SD 1.5 L0 per-head dimension (`320 / 8`).
pub const L0_HEAD_DIM_ORIG: usize = 40;
/// NAX-aligned per-head dimension (`64`), giving `inner_dim = 8 * 64 = 512`.
pub const L0_HEAD_DIM_PADDED: usize = 64;
/// Unpadded L0 projection width (`8 * 40`).
const L0_INNER_ORIG: usize = L0_NUM_HEADS * L0_HEAD_DIM_ORIG;
/// Padded L0 projection width (`8 * 64`).
const L0_INNER_PADDED: usize = L0_NUM_HEADS * L0_HEAD_DIM_PADDED;

/// Summary statistics returned by [`load_mlx_safetensors_fp16`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct LoadStats {
    /// Total tensors loaded.
    pub tensor_count: usize,
    /// Number of tensors converted from another dtype (e.g., FP32) into FP16.
    pub cast_to_fp16_count: usize,
    /// Number of SD 1.5 L0 `attn1` projection matrices pre-aligned from `head_dim=40` to `64`.
    pub l0_prealigned_count: usize,
}

/// Returns `true` if `key` & `shape` identify an SD 1.5 L0 spatial self-attention projection
/// matrix (`320x320`, `head_dim=40`) eligible for `40 -> 64` pre-alignment.
#[must_use]
pub fn is_l0_self_attn_weight(key: &str, shape: &[usize]) -> bool {
    if shape != [L0_INNER_ORIG, L0_INNER_ORIG] {
        return false;
    }
    let is_l0_block =
        key.starts_with("down_blocks.0.attentions.") || key.starts_with("up_blocks.3.attentions.");
    if !is_l0_block || !key.contains(".attn1.") {
        return false;
    }
    key.ends_with(".to_q.weight")
        || key.ends_with(".to_k.weight")
        || key.ends_with(".to_v.weight")
        || key.ends_with(".to_out.weight")
        || key.ends_with(".to_out.0.weight")
}

/// Zero-pads output rows of a `[8*40, in_dim]` projection (`to_q`, `to_k`, `to_v`) into
/// `[8*64, in_dim]` so each head's `[40, in_dim]` slice sits at `[0..40]` followed by 24 zero rows.
///
/// # Errors
///
/// Returns [`LoaderError::UnexpectedTensorShape`] if `data.len() != L0_INNER_ORIG * in_dim`.
pub fn pad_head_dim_out_matrix_f16(data: &[f16], in_dim: usize) -> Result<Vec<f16>> {
    let expected = L0_INNER_ORIG.saturating_mul(in_dim);
    if data.len() != expected {
        return Err(LoaderError::UnexpectedTensorShape {
            key: "to_qkv.weight".to_owned(),
            got: vec![data.len()],
            expected: "320 * in_dim",
        });
    }
    let mut out = vec![f16::ZERO; L0_INNER_PADDED * in_dim];
    for h in 0..L0_NUM_HEADS {
        let src_start = h * L0_HEAD_DIM_ORIG * in_dim;
        let src_end = src_start + L0_HEAD_DIM_ORIG * in_dim;
        let dst_start = h * L0_HEAD_DIM_PADDED * in_dim;
        let dst_end = dst_start + L0_HEAD_DIM_ORIG * in_dim;
        out[dst_start..dst_end].copy_from_slice(&data[src_start..src_end]);
    }
    Ok(out)
}

/// Zero-pads input columns of an `[out_dim, 8*40]` output projection (`to_out.weight`) into
/// `[out_dim, 8*64]` so padded zero lanes contribute identically `0` to the output dot product.
///
/// # Errors
///
/// Returns [`LoaderError::UnexpectedTensorShape`] if `data.len() != out_dim * L0_INNER_ORIG`.
pub fn pad_head_dim_in_matrix_f16(data: &[f16], out_dim: usize) -> Result<Vec<f16>> {
    let expected = out_dim.saturating_mul(L0_INNER_ORIG);
    if data.len() != expected {
        return Err(LoaderError::UnexpectedTensorShape {
            key: "to_out.weight".to_owned(),
            got: vec![data.len()],
            expected: "out_dim * 320",
        });
    }
    let mut out = vec![f16::ZERO; out_dim * L0_INNER_PADDED];
    for row in 0..out_dim {
        let src_row = row * L0_INNER_ORIG;
        let dst_row = row * L0_INNER_PADDED;
        for h in 0..L0_NUM_HEADS {
            let s0 = src_row + h * L0_HEAD_DIM_ORIG;
            let d0 = dst_row + h * L0_HEAD_DIM_PADDED;
            out[d0..d0 + L0_HEAD_DIM_ORIG].copy_from_slice(&data[s0..s0 + L0_HEAD_DIM_ORIG]);
        }
    }
    Ok(out)
}

/// Loads all tensors from a `.safetensors` file into MLX FP16 arrays, optionally applying
/// L0 `head_dim 40 -> 64` zero-padding pre-alignment.
///
/// # Errors
///
/// Returns [`LoaderError::Mlx`] if MLX fails to load or cast any tensor.
pub fn load_mlx_safetensors_fp16(
    path: impl AsRef<Path>,
    prealign_l0_head_dim: bool,
) -> Result<(HashMap<String, Array>, LoadStats)> {
    let path = path.as_ref();
    let loaded = Array::load_safetensors(path).map_err(|source| LoaderError::MlxIo {
        path: path.to_path_buf(),
        source,
    })?;

    let mut out = HashMap::with_capacity(loaded.len());
    let mut cast_to_fp16_count = 0_usize;
    let mut l0_prealigned_count = 0_usize;

    for (key, mut arr) in loaded {
        if arr.dtype() != Dtype::Float16 {
            arr = arr
                .as_dtype(Dtype::Float16)
                .map_err(|source| LoaderError::Mlx {
                    path: path.to_path_buf(),
                    source,
                })?;
            cast_to_fp16_count += 1;
        }

        let shape_usize: Vec<usize> = arr.shape().iter().map(|&d| d as usize).collect();
        if prealign_l0_head_dim && is_l0_self_attn_weight(&key, &shape_usize) {
            arr.eval().map_err(|source| LoaderError::Mlx {
                path: path.to_path_buf(),
                source,
            })?;
            let raw = arr.as_slice::<f16>();
            let is_out_proj = key.ends_with(".to_out.weight") || key.ends_with(".to_out.0.weight");
            let (padded, new_shape) = if is_out_proj {
                (
                    pad_head_dim_in_matrix_f16(raw, L0_INNER_ORIG)?,
                    [L0_INNER_ORIG as i32, L0_INNER_PADDED as i32],
                )
            } else {
                (
                    pad_head_dim_out_matrix_f16(raw, L0_INNER_ORIG)?,
                    [L0_INNER_PADDED as i32, L0_INNER_ORIG as i32],
                )
            };
            arr = Array::from_slice(&padded, &new_shape);
            l0_prealigned_count += 1;
        }

        out.insert(key, arr);
    }

    let stats = LoadStats {
        tensor_count: out.len(),
        cast_to_fp16_count,
        l0_prealigned_count,
    };
    debug!(
        path = %path.display(),
        tensors = stats.tensor_count,
        cast_to_fp16 = stats.cast_to_fp16_count,
        l0_prealigned = stats.l0_prealigned_count,
        "loaded safetensors weights into MLX FP16"
    );

    Ok((out, stats))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_detect_l0_self_attn_weights_only() {
        assert!(is_l0_self_attn_weight(
            "down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q.weight",
            &[320, 320]
        ));
        assert!(is_l0_self_attn_weight(
            "up_blocks.3.attentions.2.transformer_blocks.0.attn1.to_out.weight",
            &[320, 320]
        ));
        // Cross-attention (attn2) or L1 (640) must NOT match
        assert!(!is_l0_self_attn_weight(
            "down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k.weight",
            &[320, 384]
        ));
        assert!(!is_l0_self_attn_weight(
            "down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q.weight",
            &[640, 640]
        ));
    }

    #[test]
    fn test_should_preserve_exact_dot_products_after_head_dim_40_to_64_prealign() {
        // Build deterministic non-trivial W_q, W_k, W_v, W_out (320x320) and 2 tokens x (2x320)
        let make_mat = |seed: usize| -> Vec<f16> {
            (0..L0_INNER_ORIG * L0_INNER_ORIG)
                .map(|i| {
                    let v = (((i.wrapping_mul(37 + seed) % 199) as f32) - 100.0) * 0.002;
                    f16::from_f32(v)
                })
                .collect()
        };
        let wq = make_mat(1);
        let wk = make_mat(2);
        let wout = make_mat(3);
        let x: Vec<f32> = (0..L0_INNER_ORIG)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
            .collect();

        let wq_pad = pad_head_dim_out_matrix_f16(&wq, L0_INNER_ORIG).unwrap();
        let wk_pad = pad_head_dim_out_matrix_f16(&wk, L0_INNER_ORIG).unwrap();
        let wout_pad = pad_head_dim_in_matrix_f16(&wout, L0_INNER_ORIG).unwrap();

        let matvec = |w: &[f16], rows: usize, cols: usize, v: &[f32]| -> Vec<f32> {
            (0..rows)
                .map(|r| {
                    let base = r * cols;
                    (0..cols).map(|c| w[base + c].to_f32() * v[c]).sum()
                })
                .collect()
        };

        let q_orig = matvec(&wq, L0_INNER_ORIG, L0_INNER_ORIG, &x);
        let k_orig = matvec(&wk, L0_INNER_ORIG, L0_INNER_ORIG, &x);
        let q_pad = matvec(&wq_pad, L0_INNER_PADDED, L0_INNER_ORIG, &x);
        let k_pad = matvec(&wk_pad, L0_INNER_PADDED, L0_INNER_ORIG, &x);

        // Verify per-head Q·K dot product is bit-identical (zero lanes add 0)
        for h in 0..L0_NUM_HEADS {
            let dot_orig: f32 = (0..L0_HEAD_DIM_ORIG)
                .map(|d| q_orig[h * L0_HEAD_DIM_ORIG + d] * k_orig[h * L0_HEAD_DIM_ORIG + d])
                .sum();
            let dot_pad: f32 = (0..L0_HEAD_DIM_PADDED)
                .map(|d| q_pad[h * L0_HEAD_DIM_PADDED + d] * k_pad[h * L0_HEAD_DIM_PADDED + d])
                .sum();
            assert!((dot_orig - dot_pad).abs() < 1e-5);
        }

        // Verify output projection W_out * q_orig == W_out_pad * q_pad
        let y_orig = matvec(&wout, L0_INNER_ORIG, L0_INNER_ORIG, &q_orig);
        let y_pad = matvec(&wout_pad, L0_INNER_ORIG, L0_INNER_PADDED, &q_pad);
        for (a, b) in y_orig.iter().zip(y_pad.iter()) {
            assert!((a - b).abs() < 1e-4);
        }
    }
}
