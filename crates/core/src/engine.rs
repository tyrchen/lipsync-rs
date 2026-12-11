//! Lip-sync engine selection, inference schedules, and validated render configs.

use serde::{Deserialize, Serialize};

use crate::error::{CoreError, Result};

/// Supported lip-sync generation engines in `lipsync-rs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum EngineKind {
    /// MuseTalk 1.5 V2: single-step 256x256 latent inpainting with affine alignment + jaw mask +
    /// CAS. Ideal default for realtime 200-320px corner PiP avatars.
    MuseTalkV15,
    /// LatentSync 1.6: 512x512 3D U-Net latent diffusion with temporal motion modules.
    /// Ideal for half-screen / full-screen high-definition talking heads.
    LatentSyncV16,
}

impl EngineKind {
    /// Canonical lowercase identifier used in CLI flags and HTTP payloads.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MuseTalkV15 => "musetalk-1.5",
            Self::LatentSyncV16 => "latentsync-1.6",
        }
    }

    /// Native trained face-crop resolution in pixels.
    ///
    /// As established in `clade:RES-176`, LatentSync 1.6 checkpoints produce severe lip
    /// distortion if executed at 256px, so each engine locks its native resolution.
    #[must_use]
    pub const fn native_resolution(self) -> u32 {
        match self {
            Self::MuseTalkV15 => 256,
            Self::LatentSyncV16 => 512,
        }
    }

    /// Upstream model weight license.
    #[must_use]
    pub const fn weight_license(self) -> ModelLicense {
        match self {
            Self::MuseTalkV15 => ModelLicense::Mit,
            Self::LatentSyncV16 => ModelLicense::OpenRailPlusPlus,
        }
    }

    /// Default video frame rate expected by the model's audio window alignment.
    #[must_use]
    pub const fn native_fps(self) -> u32 {
        25
    }
}

/// Upstream weight license metadata displayed to users on download.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub enum ModelLicense {
    /// Permissive MIT license (MuseTalk 1.5).
    Mit,
    /// Permissive Apache-2.0 license (GFPGAN v1.4).
    Apache2,
    /// CreativeML OpenRAIL++ license with responsible-AI use restrictions (LatentSync 1.6).
    OpenRailPlusPlus,
}

impl ModelLicense {
    /// Human-readable SPDX-style identifier.
    #[must_use]
    pub const fn spdx_id(self) -> &'static str {
        match self {
            Self::Mit => "MIT",
            Self::Apache2 => "Apache-2.0",
            Self::OpenRailPlusPlus => "OpenRAIL++",
        }
    }
}

/// Lower-face blending mask scope for MuseTalk 1.5 V2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub enum MaskMode {
    /// Full lower-face jawline polygon (cheeks + mouth + chin).
    #[default]
    FullJaw,
    /// Tight mouth + upper-chin mask preserving the source video's original high-resolution chin
    /// contour and cheek expression (recommended for calm technical narration).
    CompactMouth,
}

/// Post-generation face enhancement mode applied before inverse-affine paste-back.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", tag = "mode")]
#[non_exhaustive]
pub enum EnhanceMode {
    /// No sharpening or super-resolution.
    None,
    /// Lightweight dual-radius luma-only Contrast Adaptive sharpening (`0.0..=1.5`).
    /// Validated in `clade:RES-176` (`strength = 0.7..=0.85`) to sharpen MuseTalk 256px lips.
    LumaCas {
        /// Sharpening gain on luma channel `Y` (recommended `0.6..=0.9`).
        strength: f32,
    },
    /// Native Apple Core ML (ANE/GPU) GFPGAN 512x512 blind face restoration blended with the
    /// upscaled MuseTalk output for crisp lower-lip, teeth, and chin detail.
    GfpganCoreMl {
        /// Restoration blend weight (`0.0..=1.0`, recommended `0.80..=0.95`).
        blend: f32,
        /// Optional subtle post-GFPGAN luma CAS strength (`0.0..=1.0`).
        #[serde(default)]
        cas_strength: f32,
    },
}

impl Default for EnhanceMode {
    fn default() -> Self {
        Self::LumaCas { strength: 0.7 }
    }
}

impl EnhanceMode {
    /// Validates enhancement parameters.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::InvalidParameter`] if parameters are non-finite or out of range.
    pub fn validate(self) -> Result<()> {
        match self {
            Self::None => Ok(()),
            Self::LumaCas { strength } => {
                if !strength.is_finite() || !(0.0..=1.5).contains(&strength) {
                    return Err(CoreError::InvalidParameter {
                        name: "enhance.strength",
                        value: strength,
                        range: "0.0..=1.5",
                    });
                }
                Ok(())
            }
            Self::GfpganCoreMl {
                blend,
                cas_strength,
            } => {
                if !blend.is_finite() || !(0.0..=1.0).contains(&blend) {
                    return Err(CoreError::InvalidParameter {
                        name: "enhance.blend",
                        value: blend,
                        range: "0.0..=1.0",
                    });
                }
                if !cas_strength.is_finite() || !(0.0..=1.0).contains(&cas_strength) {
                    return Err(CoreError::InvalidParameter {
                        name: "enhance.cas_strength",
                        value: cas_strength,
                        range: "0.0..=1.0",
                    });
                }
                Ok(())
            }
        }
    }
}

/// Diffusion ODE/SDE sampler for iterative models (LatentSync 1.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub enum SamplerKind {
    /// Standard DDIM sampler matching upstream LatentSync.
    #[default]
    Ddim,
    /// Multistep DPM-Solver++ (2M) for sharper 8-10 step convergence.
    DpmSolverPp,
}

/// Classifier-free guidance (CFG) schedule for LatentSync 1.6.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", tag = "kind")]
#[non_exhaustive]
pub enum GuidanceSchedule {
    /// Constant guidance scale across all denoising steps (`1.0` disables CFG for ~2x speedup).
    Fixed {
        /// Guidance scale (`1.0..=4.0`).
        scale: f32,
    },
    /// Strong audio guidance during early structure-forming steps, switching to `late_scale`
    /// (typically `1.0` No-CFG) for fast high-frequency texture refinement.
    Dynamic {
        /// Number of initial steps that apply `early_scale`.
        early_steps: u32,
        /// Guidance scale used for the first `early_steps` steps.
        early_scale: f32,
        /// Guidance scale used for remaining steps (typically `1.0`).
        late_scale: f32,
    },
}

impl Default for GuidanceSchedule {
    fn default() -> Self {
        Self::Fixed { scale: 1.0 }
    }
}

impl GuidanceSchedule {
    /// Returns the guidance scale for zero-based step `step_idx`.
    #[must_use]
    pub const fn scale_for_step(self, step_idx: u32) -> f32 {
        match self {
            Self::Fixed { scale } => scale,
            Self::Dynamic {
                early_steps,
                early_scale,
                late_scale,
            } => {
                if step_idx < early_steps {
                    early_scale
                } else {
                    late_scale
                }
            }
        }
    }

    /// Validates guidance scale bounds against total denoising steps.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::InvalidParameter`] or [`CoreError::InvalidDynamicCfg`] on invalid
    /// bounds.
    pub fn validate(self, total_steps: u32) -> Result<()> {
        match self {
            Self::Fixed { scale } => validate_cfg_scale("guidance.scale", scale),
            Self::Dynamic {
                early_steps,
                early_scale,
                late_scale,
            } => {
                if early_steps > total_steps {
                    return Err(CoreError::InvalidDynamicCfg {
                        early_steps,
                        total_steps,
                    });
                }
                validate_cfg_scale("guidance.early_scale", early_scale)?;
                validate_cfg_scale("guidance.late_scale", late_scale)
            }
        }
    }
}

fn validate_cfg_scale(name: &'static str, scale: f32) -> Result<()> {
    if !scale.is_finite() || !(1.0..=4.0).contains(&scale) {
        return Err(CoreError::InvalidParameter {
            name,
            value: scale,
            range: "1.0..=4.0",
        });
    }
    Ok(())
}

/// Strategy for selecting `ref_latents` in LatentSync 1.6.
///
/// `clade:RES-176` §7 demonstrated that passing the same-timestamp frame leaks the source
/// video's original mouth expression into the 13-channel U-Net. Selecting the `.avatar`'s
/// neutral closed-mouth frame prevents expression leakage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub enum ReferenceFramePolicy {
    /// Always use the `.avatar` manifest's preselected neutral closed-mouth frame (recommended).
    #[default]
    NeutralSnapshotFrame,
    /// Use the same-timestamp source frame (upstream LatentSync default behavior).
    SameTimestampFrame,
}

fn default_lip_intensity() -> f32 {
    1.0
}

/// Validated rendering configuration shared across CLI, server, and embedded Rust callers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct RenderConfig {
    /// Lip-sync model engine.
    pub engine: EngineKind,
    /// Face crop resolution in pixels (must match `engine.native_resolution()`).
    pub resolution: u32,
    /// Number of denoising steps (`1` for MuseTalk 1.5; `4..=50` for LatentSync 1.6).
    pub steps: u32,
    /// Sampler type (ignored by single-step MuseTalk 1.5).
    pub sampler: SamplerKind,
    /// Guidance schedule (ignored by single-step MuseTalk 1.5).
    pub guidance: GuidanceSchedule,
    /// Reference frame policy (used by LatentSync 1.6).
    pub reference_policy: ReferenceFramePolicy,
    /// Post-generation face sharpening / super-resolution enhancement.
    pub enhance: EnhanceMode,
    /// Deterministic RNG seed for reproducible diffusion noise.
    pub seed: u64,
    /// Maximum frames decoded per VAE streaming micro-batch (`1..=8`).
    pub vae_decode_batch: u32,
    /// Blending mask scope (`CompactMouth` preserves original chin & cheeks).
    #[serde(default)]
    pub mask_mode: MaskMode,
    /// Lip-motion amplitude scaling (`0.0..=1.0`, interpolates audio features toward silence
    /// to damp overly exaggerated mouth opening; `0.65..=0.80` recommended for tech talks).
    #[serde(default = "default_lip_intensity")]
    pub lip_intensity: f32,
    /// Symmetric 3-frame temporal smoothing weight on audio conditioning (`0.0..=0.45`,
    /// applies `[w, 1-2w, w]` to eliminate abrupt single-frame mouth pops).
    #[serde(default)]
    pub temporal_smooth: f32,
    /// Damped head stabilization strength for PiP overlays (`0.0..=1.0`; `0.75` removes 75%
    /// of head roll/sway while preserving natural subtle micro-motion).
    #[serde(default)]
    pub stabilize: f32,
    /// DeepCache cross-step deep-branch reuse interval for LatentSync 1.6 (`0` or `1` disables;
    /// `3` matches upstream `DeepCacheSDHelper(cache_interval=3, cache_branch_id=0)` for ~2x
    /// speedup with negligible quality loss).
    #[serde(default)]
    pub deepcache_interval: u32,
}

impl RenderConfig {
    /// Creates the recommended realtime default configuration for MuseTalk 1.5 V2.
    ///
    /// # Examples
    ///
    /// ```
    /// use lipsync_rs_core::{EngineKind, RenderConfig};
    ///
    /// let cfg = RenderConfig::musetalk_default();
    /// assert_eq!(cfg.engine, EngineKind::MuseTalkV15);
    /// assert_eq!(cfg.resolution, 256);
    /// assert!(cfg.validate().is_ok());
    /// ```
    #[must_use]
    pub fn musetalk_default() -> Self {
        Self {
            engine: EngineKind::MuseTalkV15,
            resolution: EngineKind::MuseTalkV15.native_resolution(),
            steps: 1,
            sampler: SamplerKind::Ddim,
            guidance: GuidanceSchedule::Fixed { scale: 1.0 },
            reference_policy: ReferenceFramePolicy::SameTimestampFrame,
            enhance: EnhanceMode::LumaCas { strength: 0.7 },
            seed: 1247,
            vae_decode_batch: 8,
            mask_mode: MaskMode::FullJaw,
            lip_intensity: 1.0,
            temporal_smooth: 0.0,
            stabilize: 0.0,
            deepcache_interval: 0,
        }
    }

    /// Creates the calm "tech-talk" preset for MuseTalk 1.5 V2: compact mouth mask (preserving
    /// original HD chin & cheeks), damped lip amplitude (`0.72`), gentle 3-frame temporal
    /// smoothing (`0.18`), rock-solid fixed desk-camera PiP (`stabilize = 0.0`), and crisp
    /// dual-radius CAS (`0.85`).
    #[must_use]
    pub fn musetalk_tech_talk() -> Self {
        Self {
            engine: EngineKind::MuseTalkV15,
            resolution: EngineKind::MuseTalkV15.native_resolution(),
            steps: 1,
            sampler: SamplerKind::Ddim,
            guidance: GuidanceSchedule::Fixed { scale: 1.0 },
            reference_policy: ReferenceFramePolicy::SameTimestampFrame,
            enhance: EnhanceMode::LumaCas { strength: 0.85 },
            seed: 1247,
            vae_decode_batch: 8,
            mask_mode: MaskMode::CompactMouth,
            lip_intensity: 0.72,
            temporal_smooth: 0.18,
            stabilize: 0.0,
            deepcache_interval: 0,
        }
    }

    /// Creates the recommended high-definition default configuration for LatentSync 1.6
    /// (`512px`, `10` steps `DPM-Solver++`, Dynamic CFG `2.5 -> 1.0` over first 7 steps,
    /// DeepCache interval `3`, same-timestamp reference frame, `vae_decode_batch = 2`).
    ///
    /// # Examples
    ///
    /// ```
    /// use lipsync_rs_core::{EngineKind, RenderConfig};
    ///
    /// let cfg = RenderConfig::latentsync_default();
    /// assert_eq!(cfg.engine, EngineKind::LatentSyncV16);
    /// assert_eq!(cfg.resolution, 512);
    /// assert_eq!(cfg.steps, 10);
    /// assert_eq!(cfg.deepcache_interval, 3);
    /// assert!(cfg.validate().is_ok());
    /// ```
    #[must_use]
    pub fn latentsync_default() -> Self {
        Self {
            engine: EngineKind::LatentSyncV16,
            resolution: EngineKind::LatentSyncV16.native_resolution(),
            steps: 10,
            sampler: SamplerKind::DpmSolverPp,
            guidance: GuidanceSchedule::Dynamic {
                early_steps: 7,
                early_scale: 2.5,
                late_scale: 1.0,
            },
            reference_policy: ReferenceFramePolicy::SameTimestampFrame,
            enhance: EnhanceMode::None,
            seed: 1247,
            vae_decode_batch: 2,
            mask_mode: MaskMode::FullJaw,
            lip_intensity: 1.0,
            temporal_smooth: 0.0,
            stabilize: 0.0,
            deepcache_interval: 3,
        }
    }

    /// Validates all cross-field invariants before dispatching GPU execution.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError`] if resolution, step count, guidance schedule, enhance strength,
    /// or streaming VAE micro-batch bounds are violated.
    pub fn validate(&self) -> Result<()> {
        let expected_res = self.engine.native_resolution();
        if self.resolution != expected_res {
            return Err(CoreError::InvalidResolution {
                engine: self.engine.as_str(),
                got: self.resolution,
                expected: expected_res,
            });
        }

        match self.engine {
            EngineKind::MuseTalkV15 => {
                if self.steps != 1 {
                    return Err(CoreError::InvalidSteps {
                        engine: self.engine.as_str(),
                        steps: self.steps,
                        min: 1,
                        max: 1,
                    });
                }
            }
            EngineKind::LatentSyncV16 => {
                if !(4..=50).contains(&self.steps) {
                    return Err(CoreError::InvalidSteps {
                        engine: self.engine.as_str(),
                        steps: self.steps,
                        min: 4,
                        max: 50,
                    });
                }
                self.guidance.validate(self.steps)?;
            }
        }

        self.enhance.validate()?;

        if !self.lip_intensity.is_finite() || !(0.0..=1.0).contains(&self.lip_intensity) {
            return Err(CoreError::InvalidParameter {
                name: "lip_intensity",
                value: self.lip_intensity,
                range: "0.0..=1.0",
            });
        }
        if !self.temporal_smooth.is_finite() || !(0.0..=0.45).contains(&self.temporal_smooth) {
            return Err(CoreError::InvalidParameter {
                name: "temporal_smooth",
                value: self.temporal_smooth,
                range: "0.0..=0.45",
            });
        }
        if !self.stabilize.is_finite() || !(0.0..=1.0).contains(&self.stabilize) {
            return Err(CoreError::InvalidParameter {
                name: "stabilize",
                value: self.stabilize,
                range: "0.0..=1.0",
            });
        }

        let max_vae_batch = match self.engine {
            EngineKind::MuseTalkV15 => 8,
            EngineKind::LatentSyncV16 => 4,
        };
        if self.vae_decode_batch == 0 || self.vae_decode_batch > max_vae_batch {
            return Err(CoreError::InvalidParameter {
                name: "vae_decode_batch",
                value: self.vae_decode_batch as f32,
                range: if max_vae_batch == 4 { "1..=4" } else { "1..=8" },
            });
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[test]
    fn test_should_validate_default_configs() {
        assert!(RenderConfig::musetalk_default().validate().is_ok());
        assert!(RenderConfig::latentsync_default().validate().is_ok());
    }

    #[test]
    fn test_should_reject_latentsync_v16_at_256px() {
        let mut cfg = RenderConfig::latentsync_default();
        cfg.resolution = 256;
        let err = cfg.validate().unwrap_err();
        assert!(matches!(
            err,
            CoreError::InvalidResolution {
                got: 256,
                expected: 512,
                ..
            }
        ));
    }

    #[test]
    fn test_should_reject_dynamic_cfg_when_early_steps_exceed_total() {
        let mut cfg = RenderConfig::latentsync_default();
        cfg.steps = 8;
        cfg.guidance = GuidanceSchedule::Dynamic {
            early_steps: 10,
            early_scale: 2.0,
            late_scale: 1.0,
        };
        let err = cfg.validate().unwrap_err();
        assert!(matches!(
            err,
            CoreError::InvalidDynamicCfg {
                early_steps: 10,
                total_steps: 8
            }
        ));
    }

    #[rstest]
    #[case(0, 2.0)]
    #[case(3, 2.0)]
    #[case(4, 1.0)]
    #[case(9, 1.0)]
    fn test_should_schedule_dynamic_cfg_scale(#[case] step: u32, #[case] expected: f32) {
        let sched = GuidanceSchedule::Dynamic {
            early_steps: 4,
            early_scale: 2.0,
            late_scale: 1.0,
        };
        assert!((sched.scale_for_step(step) - expected).abs() < f32::EPSILON);
    }

    #[test]
    fn test_should_reject_excessive_latentsync_vae_batch() {
        let mut cfg = RenderConfig::latentsync_default();
        cfg.vae_decode_batch = 16;
        assert!(matches!(
            cfg.validate().unwrap_err(),
            CoreError::InvalidParameter {
                name: "vae_decode_batch",
                ..
            }
        ));
    }
}
