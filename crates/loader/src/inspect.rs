//! Zero-memory-overhead safetensors header inspector.
//!
//! Reads only the 8-byte header length and JSON header prefix so multi-gigabyte checkpoints
//! can be audited in milliseconds without mapping tensor payloads into RAM.
#![allow(clippy::disallowed_types, clippy::disallowed_methods)]

use std::{
    collections::BTreeMap,
    fs::File,
    io::Read,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};

use crate::{
    error::{LoaderError, Result},
    prealign::is_l0_self_attn_weight,
};

/// Upper bound on safetensors JSON header size (64 MiB) to guard against malformed inputs.
const MAX_HEADER_BYTES: usize = 64 * 1024 * 1024;

/// Metadata for a single tensor entry inside a `.safetensors` header.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TensorMeta {
    /// Tensor dtype string (e.g., `"F16"`, `"F32"`, `"BF16"`).
    pub dtype: String,
    /// Dimension extents.
    pub shape: Vec<usize>,
    /// Payload byte length.
    pub nbytes: u64,
}

/// Summary audit of a `.safetensors` checkpoint header.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct SafetensorsSummary {
    /// File path inspected.
    pub path: PathBuf,
    /// Number of tensors (excluding `__metadata__`).
    pub tensor_count: usize,
    /// Total scalar parameter count.
    pub total_params: u64,
    /// Total tensor payload size in bytes.
    pub total_bytes: u64,
    /// Count of tensors grouped by dtype string.
    pub dtype_counts: BTreeMap<String, usize>,
    /// Count of SD 1.5 L0 `head_dim=40` self-attention weights eligible for `40 -> 64`
    /// pre-alignment.
    pub l0_prealign_candidates: usize,
    /// Count of tensors stored in `F32` (flagging potential silent FP32 upcast risk).
    pub fp32_tensor_count: usize,
}

#[derive(Debug, Deserialize)]
struct RawTensorEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

/// Parses only the JSON header of `path` and returns a [`SafetensorsSummary`].
///
/// # Errors
///
/// Returns [`LoaderError::Io`] or [`LoaderError::InvalidSafetensors`] if the file cannot be
/// read or its header is malformed.
pub fn inspect_safetensors_header(path: impl AsRef<Path>) -> Result<SafetensorsSummary> {
    let path = path.as_ref();
    let mut file = File::open(path).map_err(|source| LoaderError::Io {
        path: path.to_path_buf(),
        source,
    })?;

    let mut len_buf = [0_u8; 8];
    file.read_exact(&mut len_buf)
        .map_err(|source| LoaderError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    let header_len_u64 = u64::from_le_bytes(len_buf);
    let header_len =
        usize::try_from(header_len_u64).map_err(|_| LoaderError::InvalidSafetensors {
            path: path.to_path_buf(),
            reason: format!("header length {header_len_u64} overflows usize"),
        })?;
    if header_len == 0 || header_len > MAX_HEADER_BYTES {
        return Err(LoaderError::InvalidSafetensors {
            path: path.to_path_buf(),
            reason: format!("header length {header_len} outside 1..={MAX_HEADER_BYTES}"),
        });
    }

    let mut header_bytes = vec![0_u8; header_len];
    file.read_exact(&mut header_bytes)
        .map_err(|source| LoaderError::Io {
            path: path.to_path_buf(),
            source,
        })?;

    let raw_map: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&header_bytes)
        .map_err(|e| LoaderError::InvalidSafetensors {
            path: path.to_path_buf(),
            reason: format!("malformed JSON header: {e}"),
        })?;

    let mut tensor_count = 0_usize;
    let mut total_params = 0_u64;
    let mut total_bytes = 0_u64;
    let mut dtype_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut l0_prealign_candidates = 0_usize;
    let mut fp32_tensor_count = 0_usize;

    for (key, value) in raw_map {
        if key == "__metadata__" {
            continue;
        }
        let entry: RawTensorEntry =
            serde_json::from_value(value).map_err(|e| LoaderError::InvalidSafetensors {
                path: path.to_path_buf(),
                reason: format!("invalid tensor entry `{key}`: {e}"),
            })?;
        let params: u64 = entry
            .shape
            .iter()
            .try_fold(1_u64, |acc, &d| acc.checked_mul(d as u64))
            .ok_or_else(|| LoaderError::InvalidSafetensors {
                path: path.to_path_buf(),
                reason: format!("parameter count overflow for `{key}`"),
            })?;
        let nbytes = entry.data_offsets[1].saturating_sub(entry.data_offsets[0]);

        tensor_count += 1;
        total_params = total_params.saturating_add(params);
        total_bytes = total_bytes.saturating_add(nbytes);
        *dtype_counts.entry(entry.dtype.clone()).or_insert(0) += 1;
        if entry.dtype == "F32" {
            fp32_tensor_count += 1;
        }
        if is_l0_self_attn_weight(&key, &entry.shape) {
            l0_prealign_candidates += 1;
        }
    }

    Ok(SafetensorsSummary {
        path: path.to_path_buf(),
        tensor_count,
        total_params,
        total_bytes,
        dtype_counts,
        l0_prealign_candidates,
        fp32_tensor_count,
    })
}
