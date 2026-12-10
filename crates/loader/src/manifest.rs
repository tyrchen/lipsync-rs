//! Canonical Hugging Face model manifests and inference-only file filtering.

use lipsync_rs_core::{EngineKind, ModelLicense};
use serde::Serialize;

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
    /// Exact files required for inference.
    pub required_files: &'static [&'static str],
    /// Non-inference training/evaluation files explicitly skipped during download.
    pub skipped_training_artifacts: &'static [&'static str],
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
/// assert!(ls.skipped_training_artifacts.contains(&"stable_syncnet.pt"));
/// ```
#[must_use]
pub const fn repo_spec_for(engine: EngineKind) -> ModelRepoSpec {
    match engine {
        EngineKind::MuseTalkV15 => ModelRepoSpec {
            engine,
            repo_id: "mlx-community/MuseTalk-1.5-fp16",
            license: ModelLicense::Mit,
            license_notice: "MuseTalk 1.5 weights (TMElyralab/MuseTalk, MLX port) are MIT-licensed; commercial use permitted.",
            required_files: &[
                "config.json",
                "unet.safetensors",
                "vae.safetensors",
                "whisper_encoder.safetensors",
            ],
            skipped_training_artifacts: &[],
        },
        EngineKind::LatentSyncV16 => ModelRepoSpec {
            engine,
            repo_id: "ByteDance/LatentSync-1.6",
            license: ModelLicense::OpenRailPlusPlus,
            license_notice: "LatentSync 1.6 weights (ByteDance) are governed by CreativeML OpenRAIL++ with responsible-AI use restrictions; see https://huggingface.co/ByteDance/LatentSync-1.6.",
            required_files: &["config.json", "latentsync_unet.pt", "whisper/tiny.pt"],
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_prune_latentsync_training_artifacts() {
        let spec = repo_spec_for(EngineKind::LatentSyncV16);
        assert!(!spec.required_files.contains(&"stable_syncnet.pt"));
        assert!(
            spec.skipped_training_artifacts
                .contains(&"stable_syncnet.pt")
        );
        assert!(spec.skipped_training_artifacts.len() >= 6);
    }
}
