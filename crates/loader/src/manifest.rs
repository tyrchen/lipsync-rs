//! Canonical Hugging Face model manifests and inference-only file filtering.

use std::str::FromStr;

use lipsync_rs_core::{EngineKind, ModelLicense};
use serde::{Deserialize, Serialize};

/// Downloadable inference model package hosted on Hugging Face Hub.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub enum ModelAsset {
    /// MuseTalk 1.5 V2 FP16 weights + shared VAE and Whisper-tiny encoders (`~1.88 GB`).
    MuseTalkV15,
    /// Native MLX BF16 GFPGAN v1.4 512px face enhancer (`~170 MB`).
    GfpganV14Mlx,
    /// Native MLX FP16 LatentSync 1.6 512px 3D U-Net (`~2.54 GB`).
    LatentSyncV16Mlx,
}

impl ModelAsset {
    /// Canonical lowercase identifier used in CLI flags and HTTP payloads.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MuseTalkV15 => "musetalk",
            Self::GfpganV14Mlx => "gfpgan",
            Self::LatentSyncV16Mlx => "latentsync",
        }
    }

    /// Subdirectory under `<models_dir>` where this asset's files are installed.
    #[must_use]
    pub const fn local_subdir(self) -> &'static str {
        match self {
            Self::MuseTalkV15 => "musetalk-1.5-fp16",
            Self::GfpganV14Mlx => "gfpgan-mlx",
            Self::LatentSyncV16Mlx => "latentsync-1.6",
        }
    }

    /// Default assets downloaded automatically on first run so the recommended
    /// MuseTalk 1.5 + MLX GFPGAN 512px pipeline works out of the box.
    pub const DEFAULT_STARTUP_ASSETS: &'static [Self] = &[Self::MuseTalkV15, Self::GfpganV14Mlx];

    /// All downloadable MLX assets.
    pub const ALL: &'static [Self] = &[
        Self::MuseTalkV15,
        Self::GfpganV14Mlx,
        Self::LatentSyncV16Mlx,
    ];
}

impl From<EngineKind> for ModelAsset {
    fn from(engine: EngineKind) -> Self {
        match engine {
            EngineKind::MuseTalkV15 => Self::MuseTalkV15,
            EngineKind::LatentSyncV16 => Self::LatentSyncV16Mlx,
        }
    }
}

impl FromStr for ModelAsset {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "musetalk" | "musetalk-1.5" | "musetalk-v15" => Ok(Self::MuseTalkV15),
            "gfpgan" | "gfpgan-mlx" | "gfpgan-v1.4" | "gfpgan-v14" => Ok(Self::GfpganV14Mlx),
            "latentsync" | "latentsync-1.6" | "latentsync-v16" => Ok(Self::LatentSyncV16Mlx),
            other => Err(format!(
                "unknown model asset `{other}`; expected one of: musetalk, gfpgan, latentsync"
            )),
        }
    }
}

/// Canonical Hugging Face repository specification for a downloadable model asset.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct AssetRepoSpec {
    /// Target downloadable asset.
    pub asset: ModelAsset,
    /// Hugging Face Hub repository ID (`owner/repo`).
    pub repo_id: &'static str,
    /// Target subdirectory under `<models_dir>`.
    pub local_subdir: &'static str,
    /// Upstream weight license.
    pub license: ModelLicense,
    /// Short license notice displayed to users before download.
    pub license_notice: &'static str,
    /// Approximate total download size in bytes for UI/CLI display.
    pub approx_size_bytes: u64,
    /// Exact files required for inference.
    pub required_files: &'static [&'static str],
    /// Non-inference training/evaluation files explicitly skipped or pruned.
    pub skipped_training_artifacts: &'static [&'static str],
}

/// Canonical Hugging Face repository specification for a lip-sync engine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct ModelRepoSpec {
    /// Target lip-sync engine.
    pub engine: EngineKind,
    /// Hugging Face Hub repository ID.
    pub repo_id: &'static str,
    /// Upstream weight license.
    pub license: ModelLicense,
    /// Short license notice displayed to users before download.
    pub license_notice: &'static str,
    /// Approximate total download size in bytes for UI/CLI display.
    pub approx_size_bytes: u64,
    /// Exact files required for inference.
    pub required_files: &'static [&'static str],
    /// Non-inference training/evaluation files explicitly skipped during download.
    pub skipped_training_artifacts: &'static [&'static str],
}

/// Returns the canonical Hugging Face repository manifest for `asset`.
#[must_use]
pub const fn asset_spec_for(asset: ModelAsset) -> AssetRepoSpec {
    match asset {
        ModelAsset::MuseTalkV15 => AssetRepoSpec {
            asset,
            repo_id: "mlx-community/MuseTalk-1.5-fp16",
            local_subdir: asset.local_subdir(),
            license: ModelLicense::Mit,
            license_notice: "MuseTalk 1.5 weights (TMElyralab/MuseTalk, MLX port) are MIT-licensed; commercial use permitted.",
            approx_size_bytes: 1_884_000_000,
            required_files: &[
                "config.json",
                "unet.safetensors",
                "vae.safetensors",
                "whisper_encoder.safetensors",
            ],
            skipped_training_artifacts: &[],
        },
        ModelAsset::GfpganV14Mlx => AssetRepoSpec {
            asset,
            repo_id: "mlpupil/gfpgan-v1.4-mlx",
            local_subdir: asset.local_subdir(),
            license: ModelLicense::Apache2,
            license_notice: "GFPGAN v1.4 weights (TencentARC/GFPGAN, MLX BF16 conversion) are Apache-2.0 licensed.",
            approx_size_bytes: 170_104_186,
            required_files: &["gfpgan_v1.4_mlx.safetensors"],
            skipped_training_artifacts: &[],
        },
        ModelAsset::LatentSyncV16Mlx => AssetRepoSpec {
            asset,
            repo_id: "mlpupil/latentsync-1.6-mlx",
            local_subdir: asset.local_subdir(),
            license: ModelLicense::OpenRailPlusPlus,
            license_notice: "LatentSync 1.6 weights (ByteDance/LatentSync-1.6, MLX FP16 conversion) are governed by CreativeML OpenRAIL++ with responsible-AI use restrictions; see https://huggingface.co/ByteDance/LatentSync-1.6.",
            approx_size_bytes: 2_536_073_800,
            required_files: &["config.json", "latentsync_unet_mlx.safetensors"],
            skipped_training_artifacts: &[
                "stable_syncnet.pt",
                "auxiliary/i3d_torchscript.pt",
                "auxiliary/koniq_pretrained.pkl",
                "auxiliary/sfd_face.pth",
                "auxiliary/syncnet_v2.model",
                "auxiliary/vgg16-397923af.pth",
                "auxiliary/vit_g_hybrid_pt_1200e_ssv2_ft.pth",
            ],
        },
    }
}

/// Returns the canonical Hugging Face repository manifest for `engine`.
///
/// # Examples
///
/// ```
/// use lipsync_rs_core::{EngineKind, ModelLicense};
/// use lipsync_rs_loader::repo_spec_for;
///
/// let mt = repo_spec_for(EngineKind::MuseTalkV15);
/// assert_eq!(mt.license, ModelLicense::Mit);
/// assert!(mt.required_files.contains(&"unet.safetensors"));
///
/// let ls = repo_spec_for(EngineKind::LatentSyncV16);
/// assert_eq!(ls.license, ModelLicense::OpenRailPlusPlus);
/// assert!(ls.required_files.contains(&"latentsync_unet_mlx.safetensors"));
/// assert!(ls.skipped_training_artifacts.contains(&"stable_syncnet.pt"));
/// ```
#[must_use]
pub const fn repo_spec_for(engine: EngineKind) -> ModelRepoSpec {
    let spec = match engine {
        EngineKind::MuseTalkV15 => asset_spec_for(ModelAsset::MuseTalkV15),
        EngineKind::LatentSyncV16 => asset_spec_for(ModelAsset::LatentSyncV16Mlx),
    };
    ModelRepoSpec {
        engine,
        repo_id: spec.repo_id,
        license: spec.license,
        license_notice: spec.license_notice,
        approx_size_bytes: spec.approx_size_bytes,
        required_files: spec.required_files,
        skipped_training_artifacts: spec.skipped_training_artifacts,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_prune_latentsync_training_artifacts() {
        let spec = repo_spec_for(EngineKind::LatentSyncV16);
        assert_eq!(spec.repo_id, "mlpupil/latentsync-1.6-mlx");
        assert!(
            spec.required_files
                .contains(&"latentsync_unet_mlx.safetensors")
        );
        assert!(!spec.required_files.contains(&"stable_syncnet.pt"));
        assert!(
            spec.skipped_training_artifacts
                .contains(&"stable_syncnet.pt")
        );
        assert!(spec.skipped_training_artifacts.len() >= 6);
    }

    #[test]
    fn test_should_expose_gfpgan_mlx_manifest() {
        let spec = asset_spec_for(ModelAsset::GfpganV14Mlx);
        assert_eq!(spec.repo_id, "mlpupil/gfpgan-v1.4-mlx");
        assert_eq!(spec.local_subdir, "gfpgan-mlx");
        assert_eq!(spec.license, ModelLicense::Apache2);
        assert_eq!(spec.required_files, &["gfpgan_v1.4_mlx.safetensors"]);
    }

    #[test]
    fn test_should_parse_model_asset_aliases() {
        assert_eq!(
            "musetalk".parse::<ModelAsset>(),
            Ok(ModelAsset::MuseTalkV15)
        );
        assert_eq!("gfpgan".parse::<ModelAsset>(), Ok(ModelAsset::GfpganV14Mlx));
        assert_eq!(
            "gfpgan-mlx".parse::<ModelAsset>(),
            Ok(ModelAsset::GfpganV14Mlx)
        );
        assert_eq!(
            "latentsync".parse::<ModelAsset>(),
            Ok(ModelAsset::LatentSyncV16Mlx)
        );
        assert!("unknown".parse::<ModelAsset>().is_err());
    }
}
