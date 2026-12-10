//! `.avatar` precomputed source-video snapshot specification (`clade:RFC-87` §2).
//!
//! Offline `lipsync prepare` runs Core ML face detection/landmarks and VAE encoding once,
//! persisting a portable `.avatar` directory so subsequent renders skip 80% of pipeline work.
//!
//! Manifest opening runs synchronously during CLI startup or inside a dedicated blocking
//! worker (never directly on an async Tokio executor thread).
#![allow(clippy::disallowed_methods)]

use std::{
    fs,
    num::NonZeroU32,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};

use crate::{
    engine::EngineKind,
    error::{CoreError, Result},
};

/// Current `.avatar` snapshot schema version.
pub const AVATAR_FORMAT_VERSION: u32 = 1;

/// Standard filenames stored inside a `.avatar` snapshot directory.
pub const MANIFEST_FILENAME: &str = "manifest.json";
/// Per-frame smoothed 5-point affine transforms and 3:4 bounding boxes.
pub const TRACKING_FILENAME: &str = "tracking.safetensors";
/// Pre-rasterized 106-landmark feathered jawline masks.
pub const MASKS_FILENAME: &str = "masks.safetensors";
/// Pre-encoded 8-channel FP16 MuseTalk 1.5 latents (`[N, 32, 32, 8]`).
pub const LATENTS_256_FILENAME: &str = "latents_256.safetensors";
/// Pre-encoded FP16 LatentSync 1.6 ref/masked/mask latents (`64x64`).
pub const LATENTS_512_FILENAME: &str = "latents_512.safetensors";
/// Normalized 25 fps source background frames container.
pub const SOURCE_FRAMES_FILENAME: &str = "source_frames.mov";

/// Row-major 2x3 affine transformation matrix `[[a, b, tx], [c, d, ty]]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AffineMatrix2x3 {
    /// Six affine coefficients in row-major order.
    pub coeffs: [f32; 6],
}

impl AffineMatrix2x3 {
    /// Identity 2x3 transform.
    #[must_use]
    pub const fn identity() -> Self {
        Self {
            coeffs: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        }
    }

    /// Computes the analytical inverse of this 2D affine matrix, returning `None` if singular.
    ///
    /// # Examples
    ///
    /// ```
    /// use lipsync_rs_core::AffineMatrix2x3;
    ///
    /// let m = AffineMatrix2x3 { coeffs: [2.0, 0.0, 10.0, 0.0, 2.0, 20.0] };
    /// let inv = m.invert().expect("invertible");
    /// assert!((inv.coeffs[0] - 0.5).abs() < 1e-6);
    /// assert!((inv.coeffs[2] + 5.0).abs() < 1e-6);
    /// ```
    #[must_use]
    pub fn invert(self) -> Option<Self> {
        let [a, b, tx, c, d, ty] = self.coeffs;
        let det = a * d - b * c;
        if !det.is_finite() || det.abs() < 1e-9 {
            return None;
        }
        let inv_det = 1.0 / det;
        let ia = d * inv_det;
        let ib = -b * inv_det;
        let ic = -c * inv_det;
        let id = a * inv_det;
        let itx = -(ia * tx + ib * ty);
        let ity = -(ic * tx + id * ty);
        Some(Self {
            coeffs: [ia, ib, itx, ic, id, ity],
        })
    }
}

/// Integer bounding box `[x1, y1, x2, y2]` in pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FaceBox {
    /// Left X coordinate (inclusive).
    pub x1: u32,
    /// Top Y coordinate (inclusive).
    pub y1: u32,
    /// Right X coordinate (exclusive).
    pub x2: u32,
    /// Bottom Y coordinate (exclusive).
    pub y2: u32,
}

impl FaceBox {
    /// Box width in pixels.
    #[must_use]
    pub const fn width(self) -> u32 {
        self.x2.saturating_sub(self.x1)
    }

    /// Box height in pixels.
    #[must_use]
    pub const fn height(self) -> u32 {
        self.y2.saturating_sub(self.y1)
    }
}

/// Seamless ping-pong frame indexer (`0, 1, ..., N-1, N-2, ..., 1, 0, ...`).
///
/// Used whenever the target narration audio is longer than the prerecorded `.avatar` clip,
/// guaranteeing zero jump cuts at loop boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PingPongIndex {
    frame_count: NonZeroU32,
}

impl PingPongIndex {
    /// Creates a ping-pong indexer over `frame_count` source frames.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::num::NonZeroU32;
    /// use lipsync_rs_core::PingPongIndex;
    ///
    /// let pp = PingPongIndex::new(NonZeroU32::new(4).unwrap());
    /// let seq: Vec<usize> = (0..8).map(|i| pp.map(i)).collect();
    /// assert_eq!(seq, vec![0, 1, 2, 3, 2, 1, 0, 1]);
    /// ```
    #[must_use]
    pub const fn new(frame_count: NonZeroU32) -> Self {
        Self { frame_count }
    }

    /// Maps an arbitrary monotonically increasing output frame index to a source frame index.
    #[must_use]
    pub const fn map(self, output_frame: usize) -> usize {
        let n = self.frame_count.get() as usize;
        if n == 1 {
            return 0;
        }
        let period = 2 * (n - 1);
        let pos = output_frame % period;
        if pos < n { pos } else { period - pos }
    }
}

/// JSON manifest stored at `<snapshot>.avatar/manifest.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
#[non_exhaustive]
pub struct AvatarManifest {
    /// Format version (`AVATAR_FORMAT_VERSION`).
    pub format_version: u32,
    /// Human-readable avatar identifier (e.g., `"tyr"`).
    pub name: String,
    /// Original normalized video width in pixels.
    pub width: NonZeroU32,
    /// Original normalized video height in pixels.
    pub height: NonZeroU32,
    /// Normalized video frame rate (always `25` for MuseTalk & LatentSync).
    pub fps: NonZeroU32,
    /// Number of prerecorded frames in this snapshot.
    pub frame_count: NonZeroU32,
    /// Zero-based index of the most neutral closed-mouth frame (used by LatentSync 1.6
    /// to prevent same-frame expression leakage).
    pub neutral_frame_idx: u32,
    /// Whether `latents_256.safetensors` (MuseTalk 1.5) is present.
    pub has_latents_256: bool,
    /// Whether `latents_512.safetensors` (LatentSync 1.6) is present.
    pub has_latents_512: bool,
}

impl AvatarManifest {
    /// Creates a new v1 `.avatar` manifest.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn new(
        name: String,
        width: NonZeroU32,
        height: NonZeroU32,
        fps: NonZeroU32,
        frame_count: NonZeroU32,
        neutral_frame_idx: u32,
        has_latents_256: bool,
        has_latents_512: bool,
    ) -> Self {
        Self {
            format_version: AVATAR_FORMAT_VERSION,
            name,
            width,
            height,
            fps,
            frame_count,
            neutral_frame_idx,
            has_latents_256,
            has_latents_512,
        }
    }

    /// Validates semantic invariants of a loaded `.avatar` manifest.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError`] if the schema version is unsupported, `neutral_frame_idx` is out
    /// of bounds, or no latent cache is declared.
    pub fn validate(&self, root: &Path) -> Result<()> {
        if self.format_version != AVATAR_FORMAT_VERSION {
            return Err(CoreError::UnsupportedAvatarVersion {
                got: self.format_version,
                supported: AVATAR_FORMAT_VERSION,
            });
        }
        if self.name.is_empty() || self.name.len() > 64 {
            return Err(CoreError::InvalidAvatarSnapshot {
                path: root.to_path_buf(),
                reason: "avatar name must be 1..=64 bytes".to_owned(),
            });
        }
        if self.neutral_frame_idx >= self.frame_count.get() {
            return Err(CoreError::InvalidAvatarSnapshot {
                path: root.to_path_buf(),
                reason: format!(
                    "neutral_frame_idx ({}) >= frame_count ({})",
                    self.neutral_frame_idx,
                    self.frame_count.get()
                ),
            });
        }
        if !self.has_latents_256 && !self.has_latents_512 {
            return Err(CoreError::InvalidAvatarSnapshot {
                path: root.to_path_buf(),
                reason: "snapshot must contain at least one latent cache (256 or 512)".to_owned(),
            });
        }
        Ok(())
    }

    /// Returns `true` if this snapshot contains pre-encoded latents for `engine`.
    #[must_use]
    pub const fn supports_engine(&self, engine: EngineKind) -> bool {
        match engine {
            EngineKind::MuseTalkV15 => self.has_latents_256,
            EngineKind::LatentSyncV16 => self.has_latents_512,
        }
    }
}

/// Validated handle to an on-disk `.avatar` snapshot directory.
#[derive(Debug, Clone)]
pub struct AvatarSnapshot {
    root: PathBuf,
    manifest: AvatarManifest,
}

impl AvatarSnapshot {
    /// Opens and validates an `.avatar` snapshot directory on disk.
    ///
    /// Verifies `manifest.json` schema, required asset files (`tracking.safetensors`,
    /// `masks.safetensors`, `source_frames.mov`), and declared latent caches.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError`] if the directory does not exist, JSON fails to parse, or any
    /// declared asset file is missing.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let root = path.as_ref().to_path_buf();
        if !root.is_dir() {
            return Err(CoreError::InvalidAvatarSnapshot {
                path: root,
                reason: "snapshot path is not a directory".to_owned(),
            });
        }

        let manifest_path = root.join(MANIFEST_FILENAME);
        let raw = fs::read_to_string(&manifest_path).map_err(|source| CoreError::Io {
            path: manifest_path.clone(),
            source,
        })?;
        let manifest: AvatarManifest =
            serde_json::from_str(&raw).map_err(|source| CoreError::Json {
                path: manifest_path,
                source,
            })?;
        manifest.validate(&root)?;

        for required in [TRACKING_FILENAME, MASKS_FILENAME, SOURCE_FRAMES_FILENAME] {
            ensure_file_exists(&root, required)?;
        }
        if manifest.has_latents_256 {
            ensure_file_exists(&root, LATENTS_256_FILENAME)?;
        }
        if manifest.has_latents_512 {
            ensure_file_exists(&root, LATENTS_512_FILENAME)?;
        }

        Ok(Self { root, manifest })
    }

    /// Root directory of the `.avatar` snapshot.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Parsed and validated manifest metadata.
    #[must_use]
    pub const fn manifest(&self) -> &AvatarManifest {
        &self.manifest
    }

    /// Ping-pong frame indexer for looping this snapshot seamlessly over any audio length.
    #[must_use]
    pub const fn ping_pong(&self) -> PingPongIndex {
        PingPongIndex::new(self.manifest.frame_count)
    }

    /// Path to `tracking.safetensors`.
    #[must_use]
    pub fn tracking_path(&self) -> PathBuf {
        self.root.join(TRACKING_FILENAME)
    }

    /// Path to `masks.safetensors`.
    #[must_use]
    pub fn masks_path(&self) -> PathBuf {
        self.root.join(MASKS_FILENAME)
    }

    /// Path to `source_frames.mov`.
    #[must_use]
    pub fn source_frames_path(&self) -> PathBuf {
        self.root.join(SOURCE_FRAMES_FILENAME)
    }

    /// Path to pre-encoded latents for `engine`, if available in this snapshot.
    #[must_use]
    pub fn latents_path(&self, engine: EngineKind) -> Option<PathBuf> {
        if !self.manifest.supports_engine(engine) {
            return None;
        }
        let file = match engine {
            EngineKind::MuseTalkV15 => LATENTS_256_FILENAME,
            EngineKind::LatentSyncV16 => LATENTS_512_FILENAME,
        };
        Some(self.root.join(file))
    }
}

fn ensure_file_exists(root: &Path, filename: &str) -> Result<()> {
    let p = root.join(filename);
    if !p.is_file() {
        return Err(CoreError::InvalidAvatarSnapshot {
            path: root.to_path_buf(),
            reason: format!("missing required snapshot file `{filename}`"),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;

    use super::*;

    fn sample_manifest() -> AvatarManifest {
        AvatarManifest {
            format_version: AVATAR_FORMAT_VERSION,
            name: "tyr".to_owned(),
            width: NonZeroU32::new(1080).unwrap(),
            height: NonZeroU32::new(1920).unwrap(),
            fps: NonZeroU32::new(25).unwrap(),
            frame_count: NonZeroU32::new(750).unwrap(),
            neutral_frame_idx: 12,
            has_latents_256: true,
            has_latents_512: false,
        }
    }

    #[test]
    fn test_should_ping_pong_seamlessly_for_single_and_multi_frames() {
        let one = PingPongIndex::new(NonZeroU32::new(1).unwrap());
        assert_eq!(
            (0..5).map(|i| one.map(i)).collect::<Vec<_>>(),
            vec![0, 0, 0, 0, 0]
        );

        let four = PingPongIndex::new(NonZeroU32::new(4).unwrap());
        let seq: Vec<usize> = (0..10).map(|i| four.map(i)).collect();
        assert_eq!(seq, vec![0, 1, 2, 3, 2, 1, 0, 1, 2, 3]);
    }

    #[test]
    fn test_should_invert_affine_matrix_accurately() {
        let theta = 0.35_f32;
        let (s, c) = theta.sin_cos();
        let m = AffineMatrix2x3 {
            coeffs: [1.5 * c, -1.5 * s, 42.0, 1.5 * s, 1.5 * c, -18.5],
        };
        let inv = m.invert().unwrap();
        let [a, b, tx, c2, d, ty] = m.coeffs;
        let [ia, ib, itx, ic, id, ity] = inv.coeffs;
        // M * inv(M) == I
        assert!((a * ia + b * ic - 1.0).abs() < 1e-5);
        assert!((a * ib + b * id).abs() < 1e-5);
        assert!((a * itx + b * ity + tx).abs() < 1e-4);
        assert!((c2 * ia + d * ic).abs() < 1e-5);
        assert!((c2 * ib + d * id - 1.0).abs() < 1e-5);
        assert!((c2 * itx + d * ity + ty).abs() < 1e-4);
    }

    #[test]
    fn test_should_open_valid_avatar_snapshot_directory() {
        let dir = tempdir().unwrap();
        let manifest = sample_manifest();
        fs::write(
            dir.path().join(MANIFEST_FILENAME),
            serde_json::to_string_pretty(&manifest).unwrap(),
        )
        .unwrap();
        for f in [
            TRACKING_FILENAME,
            MASKS_FILENAME,
            SOURCE_FRAMES_FILENAME,
            LATENTS_256_FILENAME,
        ] {
            fs::write(dir.path().join(f), b"stub").unwrap();
        }

        let snap = AvatarSnapshot::open(dir.path()).unwrap();
        assert_eq!(snap.manifest().name, "tyr");
        assert!(snap.latents_path(EngineKind::MuseTalkV15).is_some());
        assert!(snap.latents_path(EngineKind::LatentSyncV16).is_none());
    }

    #[test]
    fn test_should_reject_snapshot_with_missing_latent_file() {
        let dir = tempdir().unwrap();
        let manifest = sample_manifest();
        fs::write(
            dir.path().join(MANIFEST_FILENAME),
            serde_json::to_string(&manifest).unwrap(),
        )
        .unwrap();
        for f in [TRACKING_FILENAME, MASKS_FILENAME, SOURCE_FRAMES_FILENAME] {
            fs::write(dir.path().join(f), b"stub").unwrap();
        }

        let err = AvatarSnapshot::open(dir.path()).unwrap_err();
        assert!(matches!(err, CoreError::InvalidAvatarSnapshot { .. }));
    }
}
