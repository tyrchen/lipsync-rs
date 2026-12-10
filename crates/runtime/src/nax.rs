//! Startup verification that the active `mlx.metallib` contains M5 NAX kernels.
//!
//! Streams `mlx.metallib` in bounded 1 MiB chunks on startup so a ~220 MiB Metal library is
//! never copied into RAM. Runs synchronously on startup (never on a Tokio worker thread).
#![allow(clippy::disallowed_types, clippy::disallowed_methods)]

use std::{
    fs::File,
    io::Read,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};

use crate::{
    error::{Result, RuntimeError},
    hardware::HostHardware,
};

/// Kernel symbol emitted only when MLX is built with M5 NAX support
/// (`MACOSX_DEPLOYMENT_TARGET>=26.2`).
pub const NAX_GEMM_SYMBOL: &str = "steel_gemm_fused_nax";

/// Streaming chunk size (1 MiB) for scanning `mlx.metallib`.
const SCAN_CHUNK_BYTES: usize = 1 << 20;

/// Libraries smaller than 8 MiB are JIT stubs (`metal-jit` builds) rather than AOT metallibs.
const JIT_STUB_MAX_BYTES: u64 = 8 << 20;

/// Policy governing how startup reacts if an M5+ host loads a non-NAX `mlx.metallib`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub enum NaxPolicy {
    /// Emit a structured warning and continue.
    #[default]
    Warn,
    /// Fail startup immediately with [`RuntimeError::NaxMissing`].
    Require,
}

/// Outcome of inspecting the active `mlx.metallib` for M5 NAX kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub enum NaxStatus {
    /// Host GPU is pre-M5; NAX kernels are not applicable.
    NotApplicable,
    /// NAX GEMM kernel symbols were verified inside the precompiled `mlx.metallib`.
    Present,
    /// MLX runtime confirmed NAX availability via `mlx_metal_is_nax_available` (compiled-in
    /// metallib).
    RuntimeVerified,
    /// `mlx.metallib` is a small JIT stub; kernels compile on demand.
    JitStubUnverified,
    /// Precompiled `mlx.metallib` lacks `steel_gemm_fused_nax` kernels.
    Missing,
    /// No `mlx.metallib` file was found on disk (relying on MLX built-in fallback).
    PathNotFound,
}

/// Detailed audit report produced by [`audit_nax`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct NaxAuditReport {
    /// Resolved path to `mlx.metallib`, if found.
    pub metallib_path: Option<PathBuf>,
    /// File size of `mlx.metallib` in bytes, if readable.
    pub metallib_bytes: Option<u64>,
    /// Outcome of the NAX kernel check.
    pub status: NaxStatus,
}

/// Audits whether the active `mlx.metallib` contains M5 NAX GEMM kernels.
///
/// # Errors
///
/// Returns [`RuntimeError::Mlx`] if MLX cannot be queried, or [`RuntimeError::MetallibIo`] if
/// a located `mlx.metallib` cannot be opened or read.
pub fn audit_nax(hardware: &HostHardware) -> Result<NaxAuditReport> {
    if !hardware.is_nax_capable() {
        return Ok(NaxAuditReport {
            metallib_path: None,
            metallib_bytes: None,
            status: NaxStatus::NotApplicable,
        });
    }

    let Some(path) = resolve_active_metallib_path()? else {
        let runtime_nax = mlx_rs::metal::is_nax_available().unwrap_or(false);
        return Ok(NaxAuditReport {
            metallib_path: None,
            metallib_bytes: None,
            status: if runtime_nax {
                NaxStatus::RuntimeVerified
            } else {
                NaxStatus::PathNotFound
            },
        });
    };

    audit_nax_at_path(&path)
}

/// Audits a specific `mlx.metallib` file path using bounded streaming I/O.
///
/// # Errors
///
/// Returns [`RuntimeError::MetallibIo`] if `path` cannot be read.
pub fn audit_nax_at_path(path: &Path) -> Result<NaxAuditReport> {
    let mut file = File::open(path).map_err(|source| RuntimeError::MetallibIo {
        path: path.to_path_buf(),
        source,
    })?;
    let bytes = file
        .metadata()
        .map_err(|source| RuntimeError::MetallibIo {
            path: path.to_path_buf(),
            source,
        })?
        .len();

    if bytes <= JIT_STUB_MAX_BYTES {
        return Ok(NaxAuditReport {
            metallib_path: Some(path.to_path_buf()),
            metallib_bytes: Some(bytes),
            status: NaxStatus::JitStubUnverified,
        });
    }

    let found =
        stream_contains_needle(&mut file, NAX_GEMM_SYMBOL.as_bytes()).map_err(|source| {
            RuntimeError::MetallibIo {
                path: path.to_path_buf(),
                source,
            }
        })?;

    Ok(NaxAuditReport {
        metallib_path: Some(path.to_path_buf()),
        metallib_bytes: Some(bytes),
        status: if found {
            NaxStatus::Present
        } else {
            NaxStatus::Missing
        },
    })
}

fn resolve_active_metallib_path() -> Result<Option<PathBuf>> {
    let override_path = mlx_rs::metal::metallib_path()?;
    if !override_path.is_empty() {
        let candidate = resolve_metallib_file(Path::new(&override_path));
        if candidate.is_file() {
            return Ok(Some(candidate));
        }
    }

    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        for rel in ["mlx.metallib", "Resources/mlx.metallib"] {
            let candidate = dir.join(rel);
            if candidate.is_file() {
                return Ok(Some(candidate));
            }
        }
    }

    Ok(None)
}

fn resolve_metallib_file(path: &Path) -> PathBuf {
    if path.is_dir() {
        path.join("mlx.metallib")
    } else {
        path.to_path_buf()
    }
}

fn stream_contains_needle(reader: &mut impl Read, needle: &[u8]) -> std::io::Result<bool> {
    if needle.is_empty() {
        return Ok(true);
    }
    let overlap = needle.len().saturating_sub(1);
    let mut buf = vec![0_u8; SCAN_CHUNK_BYTES + overlap];
    let mut carry = 0_usize;

    loop {
        let read_n = reader.read(&mut buf[carry..])?;
        if read_n == 0 {
            return Ok(false);
        }
        let valid_len = carry + read_n;
        let window = &buf[..valid_len];
        if window.windows(needle.len()).any(|w| w == needle) {
            return Ok(true);
        }
        if valid_len >= overlap && overlap > 0 {
            buf.copy_within(valid_len - overlap..valid_len, 0);
            carry = overlap;
        } else {
            carry = valid_len;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    #[test]
    fn test_should_find_needle_across_chunk_boundary() {
        let mut payload = vec![b'x'; SCAN_CHUNK_BYTES - 5];
        payload.extend_from_slice(NAX_GEMM_SYMBOL.as_bytes());
        payload.extend_from_slice(b"trailing");
        let mut cursor = Cursor::new(payload);
        assert!(stream_contains_needle(&mut cursor, NAX_GEMM_SYMBOL.as_bytes()).unwrap());
    }

    #[test]
    fn test_should_return_false_when_needle_absent() {
        let payload = vec![b'a'; 1024];
        let mut cursor = Cursor::new(payload);
        assert!(!stream_contains_needle(&mut cursor, NAX_GEMM_SYMBOL.as_bytes()).unwrap());
    }

    #[test]
    fn test_should_classify_small_file_as_jit_stub() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("mlx.metallib");
        std::fs::write(&p, b"small stub").unwrap();
        let rep = audit_nax_at_path(&p).unwrap();
        assert_eq!(rep.status, NaxStatus::JitStubUnverified);
    }
}
