//! High-level LatentSync 1.6 512px diffusion pipeline supporting Dynamic CFG, DDIM /
//! DPM-Solver++, neutral reference frame selection, and streaming VAE decode.

use std::{path::Path, rc::Rc};

use lipsync_rs_audio::{WhisperEncoder, damp_and_smooth_audio_chunks, slice_latentsync_chunks};
use lipsync_rs_core::{GuidanceSchedule, SamplerKind};
use lipsync_rs_vae::{AutoencoderKl, DEFAULT_MICRO_BATCH_512};
use mlx_rs::{
    Array, Dtype,
    ops::{broadcast_to, clip, concatenate, indexing::IndexOp, split_equal},
    random::{normal, seed as mlx_seed},
};

use crate::{
    error::{LatentSyncError, Result},
    sampler::{DiffusionSampler, guidance_scale_for_step},
    unet3d::{DeepCacheState, LatentSyncUnet3d},
};

/// Default LatentSync 1.6 temporal chunk length (`16` frames = `0.64 s` at 25 fps, keeping
/// peak unified GPU memory under ~7 GiB even when sharing the Mac GPU with other apps).
pub const DEFAULT_CHUNK_FRAMES: usize = 16;

/// Sampling parameters for a LatentSync 1.6 chunk denoising pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LatentSyncSampleConfig {
    /// Diffusion sampler (`Ddim` or `DpmSolverPp`).
    pub sampler: SamplerKind,
    /// Number of denoising steps (default `12`; `20` for maximum fidelity).
    pub num_steps: usize,
    /// Fixed or Dynamic CFG guidance schedule.
    pub guidance: GuidanceSchedule,
    /// Deterministic PRNG seed shared across chunks for temporal coherence.
    pub seed: u64,
    /// Streaming VAE micro-batch size (`2` recommended for 512x512).
    pub vae_micro_batch: usize,
    /// DeepCache feature reuse interval (`0` or `1` disables; `3` recommended for ~2x speedup).
    pub deepcache_interval: u32,
}

impl Default for LatentSyncSampleConfig {
    fn default() -> Self {
        Self {
            sampler: SamplerKind::DpmSolverPp,
            num_steps: 12,
            guidance: GuidanceSchedule::Dynamic {
                early_steps: 9,
                early_scale: 2.5,
                late_scale: 1.0,
            },
            seed: 1247,
            vae_micro_batch: DEFAULT_MICRO_BATCH_512,
            deepcache_interval: 3,
        }
    }
}

/// LatentSync 1.6 inference pipeline sharing `AutoencoderKl` and `WhisperEncoder` on the GPU
/// thread.
#[derive(Debug)]
pub struct LatentSyncPipeline {
    unet: LatentSyncUnet3d,
    vae: Rc<AutoencoderKl>,
    whisper: Rc<WhisperEncoder>,
}

impl LatentSyncPipeline {
    /// Creates a LatentSync 1.6 pipeline from already-loaded shared components.
    #[must_use]
    pub fn new(
        unet: LatentSyncUnet3d,
        vae: Rc<AutoencoderKl>,
        whisper: Rc<WhisperEncoder>,
    ) -> Self {
        Self { unet, vae, whisper }
    }

    /// Loads `LatentSyncUnet3d` alongside the shared `vae` and `whisper` models.
    ///
    /// # Errors
    ///
    /// Propagates weight-loading errors.
    pub fn load_with_shared(
        unet_safetensors: &Path,
        vae: Rc<AutoencoderKl>,
        whisper: Rc<WhisperEncoder>,
    ) -> Result<Self> {
        let unet = LatentSyncUnet3d::from_safetensors(unet_safetensors)?;
        Ok(Self::new(unet, vae, whisper))
    }

    /// Returns a reference to the shared VAE.
    #[must_use]
    pub fn vae(&self) -> &Rc<AutoencoderKl> {
        &self.vae
    }

    /// Returns a reference to the shared Whisper encoder.
    #[must_use]
    pub fn whisper(&self) -> &Rc<WhisperEncoder> {
        &self.whisper
    }

    /// Returns a reference to the LatentSync 1.6 3D U-Net.
    #[must_use]
    pub const fn unet(&self) -> &LatentSyncUnet3d {
        &self.unet
    }

    /// Encodes 16 kHz mono PCM into per-frame LatentSync Whisper conditioning
    /// `[num_frames, 50, 384]` in FP16.
    ///
    /// # Errors
    ///
    /// Propagates [`lipsync_rs_audio::AudioError`].
    pub fn encode_audio_16k(&self, samples_16k: &[f32], fps: u32) -> Result<Array> {
        self.encode_audio_16k_tuned(samples_16k, fps, 1.0, 0.0)
    }

    /// Encodes 16 kHz mono PCM with optional lip-motion amplitude damping (`lip_intensity`) and
    /// 3-frame temporal smoothing (`temporal_smooth`).
    ///
    /// # Errors
    ///
    /// Propagates [`lipsync_rs_audio::AudioError`].
    pub fn encode_audio_16k_tuned(
        &self,
        samples_16k: &[f32],
        fps: u32,
        lip_intensity: f32,
        temporal_smooth: f32,
    ) -> Result<Array> {
        let stacked = self.whisper.encode_pcm_16k_raw_last(samples_16k)?;
        let mut chunks = slice_latentsync_chunks(&stacked, samples_16k.len(), fps)?;
        if lip_intensity < 1.0 - 1e-4 || temporal_smooth > 1e-4 {
            let silence_pcm = vec![0.0_f32; 16_000];
            let sil_stacked = self.whisper.encode_pcm_16k_raw_last(&silence_pcm)?;
            let sil_chunks = slice_latentsync_chunks(&sil_stacked, silence_pcm.len(), fps)?;
            let mid = (sil_chunks.shape()[0] / 2).max(0);
            let sil_ref = sil_chunks.index((mid..mid + 1, .., ..));
            chunks =
                damp_and_smooth_audio_chunks(&chunks, &sil_ref, lip_intensity, temporal_smooth)?;
        }
        chunks.eval()?;
        Ok(chunks)
    }

    /// Generates `[F, 512, 512, 3]` FP16 RGB faces normalized to `[0.0, 1.0]` for one temporal
    /// chunk of `F` frames (up to `24`, default `16`).
    ///
    /// - `masked_latents`: `[F, 64, 64, 4]` FP16 masked-mouth latents
    /// - `ref_latents`: `[F, 64, 64, 4]` FP16 reference latents (either neutral frame broadcast
    ///   across `F` or same-timestamp frames)
    /// - `mask_latent_64`: `[1, 64, 64, 1]` FP16 keep-mask (`1 = keep upper`, `0 = regenerate`)
    /// - `audio_chunk`: `[F, 50, 384]` FP16 Whisper chunks
    /// - `base_noise`: `[1, 1, 64, 64, 4]` FP16 shared temporal noise seed (call
    ///   [`Self::sample_shared_noise`] once per video so adjacent chunks share identical noise).
    ///
    /// # Errors
    ///
    /// Returns [`LatentSyncError::InvalidInput`] on shape violations or propagates MLX errors.
    pub fn generate_chunk_rgb_01(
        &self,
        masked_latents: &Array,
        ref_latents: &Array,
        mask_latent_64: &Array,
        audio_chunk: &Array,
        base_noise: &Array,
        cfg: LatentSyncSampleConfig,
    ) -> Result<Array> {
        let ms = masked_latents.shape();
        if ms.len() != 4 || ms[3] != 4 {
            return Err(LatentSyncError::InvalidInput {
                reason: format!("expected masked_latents [F, H, W, 4], got {ms:?}"),
            });
        }
        let (f, h, w) = (ms[0], ms[1], ms[2]);
        let mut sampler = DiffusionSampler::new(cfg.sampler, cfg.num_steps)?;
        sampler.reset_chunk();

        // Add batch dim -> [1, F, H, W, C]
        let masked_5d = masked_latents.reshape(&[1, f, h, w, 4])?;
        let ref_5d = ref_latents.reshape(&[1, f, h, w, 4])?;
        let mask_5d = broadcast_to(&mask_latent_64.reshape(&[1, 1, h, w, 1])?, &[1, f, h, w, 1])?;
        let audio_4d = audio_chunk.reshape(&[1, f, audio_chunk.shape()[1], 384])?;

        // Pre-build doubled tensors lazily only if any step actually uses CFG > 1.0.
        let needs_cfg = (0..cfg.num_steps)
            .any(|s| guidance_scale_for_step(cfg.guidance, s, cfg.num_steps) > 1.0 + 1e-4);
        let cfg_bundle = if needs_cfg {
            let null_audio = Array::zeros::<f32>(audio_4d.shape())?.as_dtype(Dtype::Float16)?;
            Some((
                concatenate(&[&mask_5d, &mask_5d], 0)?,
                concatenate(&[&masked_5d, &masked_5d], 0)?,
                concatenate(&[&ref_5d, &ref_5d], 0)?,
                concatenate(&[&null_audio, &audio_4d], 0)?,
            ))
        } else {
            None
        };

        let mut latents = broadcast_to(base_noise, &[1, f, h, w, 4])?;
        let timesteps: Vec<usize> = sampler.timesteps().to_vec();
        let mut deepcache: Option<DeepCacheState> = None;
        let dc_interval = cfg.deepcache_interval as usize;

        for (step_idx, &t) in timesteps.iter().enumerate() {
            let scale = guidance_scale_for_step(cfg.guidance, step_idx, timesteps.len());
            let reuse_cache = dc_interval > 1 && (step_idx % dc_interval != 0);
            let noise_pred = if scale > 1.0 + 1e-4 {
                if let Some((m2, ml2, r2, a2)) = &cfg_bundle {
                    let lat2 = concatenate(&[&latents, &latents], 0)?;
                    let unet_in = concatenate(&[&lat2, m2, ml2, r2], -1)?;
                    let pred2 = self.unet.forward_5d_deepcache(
                        &unet_in,
                        t,
                        a2,
                        &mut deepcache,
                        reuse_cache,
                    )?;
                    let mut parts = split_equal(&pred2, 2, 0)?;
                    let uncond = parts.remove(0);
                    let cond = parts.remove(0);
                    let diff = cond.subtract(&uncond)?;
                    let s_arr = Array::from_f32(scale).as_dtype(Dtype::Float16)?;
                    uncond.add(&diff.multiply(&s_arr)?)?
                } else {
                    let unet_in = concatenate(&[&latents, &mask_5d, &masked_5d, &ref_5d], -1)?;
                    self.unet.forward_5d_deepcache(
                        &unet_in,
                        t,
                        &audio_4d,
                        &mut deepcache,
                        reuse_cache,
                    )?
                }
            } else {
                let unet_in = concatenate(&[&latents, &mask_5d, &masked_5d, &ref_5d], -1)?;
                self.unet.forward_5d_deepcache(
                    &unet_in,
                    t,
                    &audio_4d,
                    &mut deepcache,
                    reuse_cache,
                )?
            };

            latents = sampler.step(&noise_pred, step_idx, &latents)?;
            latents.eval()?;
        }

        let flat_latents = latents.reshape(&[f, h, w, 4])?;
        let decoded = self
            .vae
            .decode_scaled_nhwc(&flat_latents, cfg.vae_micro_batch.max(1))?;
        let half = Array::from_f32(0.5).as_dtype(Dtype::Float16)?;
        let rgb = decoded.multiply(&half)?.add(&half)?;
        let zero = Array::from_f32(0.0).as_dtype(Dtype::Float16)?;
        let one = Array::from_f32(1.0).as_dtype(Dtype::Float16)?;
        let clamped = clip(&rgb, (zero, one))?;
        clamped.eval()?;
        Ok(clamped)
    }

    /// Samples one deterministic `[1, 1, 64, 64, 4]` FP16 noise tensor shared across all video
    /// frames for maximum temporal stability.
    ///
    /// # Errors
    ///
    /// Propagates MLX RNG errors.
    pub fn sample_shared_noise(seed_val: u64, latent_hw: i32) -> Result<Array> {
        mlx_seed(seed_val)?;
        let n = normal::<f32>(&[1, 1, latent_hw, latent_hw, 4], None, None, None)?
            .as_dtype(Dtype::Float16)?;
        n.eval()?;
        Ok(n)
    }
}
