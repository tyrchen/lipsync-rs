//! High-level MuseTalk 1.5 V2 neural face-generation pipeline.
//!
//! Combines the shared [`WhisperEncoder`], [`AutoencoderKl`], and [`MuseTalkUnet2d`] to turn
//! 16 kHz audio + pre-encoded 8-channel `[masked, ref]` avatar latents into 256x256 RGB face
//! tensors in `[0.0, 1.0]` FP16 ready for the GPU paste-back Metal kernel.

use std::{path::Path, rc::Rc};

use lipsync_rs_audio::{
    WhisperEncoder, apply_musetalk_pe, damp_and_smooth_audio_chunks, slice_musetalk_chunks,
};
use lipsync_rs_vae::{AutoencoderKl, DEFAULT_MICRO_BATCH_256};
use mlx_rs::{
    Array, Dtype,
    ops::{clip, concatenate, indexing::IndexOp},
};

use crate::{
    error::{MuseTalkError, Result},
    unet::MuseTalkUnet2d,
};

/// Default U-Net batch size for MuseTalk 1.5 V2 on Apple Silicon (optimal latency/memory).
pub const DEFAULT_UNET_BATCH_SIZE: usize = 8;

/// MuseTalk 1.5 V2 inference pipeline sharing `AutoencoderKl` and `WhisperEncoder`.
#[derive(Debug)]
pub struct MuseTalkPipeline {
    unet: MuseTalkUnet2d,
    vae: Rc<AutoencoderKl>,
    whisper: Rc<WhisperEncoder>,
}

impl MuseTalkPipeline {
    /// Creates a pipeline from already-loaded shared components on the GPU thread.
    #[must_use]
    pub fn new(unet: MuseTalkUnet2d, vae: Rc<AutoencoderKl>, whisper: Rc<WhisperEncoder>) -> Self {
        Self { unet, vae, whisper }
    }

    /// Loads a self-contained `musetalk-1.5-fp16` directory containing `unet.safetensors`,
    /// `vae.safetensors`, and `whisper_encoder.safetensors`.
    ///
    /// # Errors
    ///
    /// Propagates weight-loading errors from any of the three components.
    pub fn from_pretrained_dir(dir: &Path) -> Result<Self> {
        let vae = Rc::new(AutoencoderKl::from_safetensors(
            &dir.join("vae.safetensors"),
        )?);
        let whisper = Rc::new(WhisperEncoder::load(
            dir.join("whisper_encoder.safetensors"),
        )?);
        let unet = MuseTalkUnet2d::from_safetensors(&dir.join("unet.safetensors"))?;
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

    /// Returns a reference to the MuseTalk 1.5 2D U-Net.
    #[must_use]
    pub const fn unet(&self) -> &MuseTalkUnet2d {
        &self.unet
    }

    /// Encodes 16 kHz mono PCM into per-frame positional-encoded MuseTalk audio conditioning
    /// `[num_frames, 50, 384]` in FP16.
    ///
    /// # Errors
    ///
    /// Propagates [`lipsync_rs_audio::AudioError`].
    pub fn encode_audio_16k(&self, samples_16k: &[f32], fps: u32) -> Result<Array> {
        self.encode_audio_16k_tuned(samples_16k, fps, 1.0, 0.0)
    }

    /// Encodes 16 kHz mono PCM with optional lip-motion amplitude damping (`lip_intensity` in
    /// `0.0..=1.0`) and 3-frame temporal smoothing (`temporal_smooth` in `0.0..=0.45`).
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
        let stacked = self.whisper.encode_pcm_16k(samples_16k)?;
        let mut chunks = slice_musetalk_chunks(&stacked, samples_16k.len(), fps, 2, 2)?;
        if lip_intensity < 1.0 - 1e-4 || temporal_smooth > 1e-4 {
            let silence_pcm = vec![0.0_f32; 16_000];
            let sil_stacked = self.whisper.encode_pcm_16k(&silence_pcm)?;
            let sil_chunks = slice_musetalk_chunks(&sil_stacked, silence_pcm.len(), fps, 2, 2)?;
            let mid = (sil_chunks.shape()[0] / 2).max(0);
            let sil_ref = sil_chunks.index((mid..mid + 1, .., ..));
            chunks =
                damp_and_smooth_audio_chunks(&chunks, &sil_ref, lip_intensity, temporal_smooth)?;
        }
        let with_pe = apply_musetalk_pe(&chunks)?;
        with_pe.eval()?;
        Ok(with_pe)
    }

    /// Encodes a batch of aligned 256x256 NHWC RGB faces (`[N, 256, 256, 3]` in `[0.0, 1.0]`)
    /// into MuseTalk's 8-channel `[masked_latent, ref_latent]` NHWC input `[N, 32, 32, 8]`.
    ///
    /// The lower half (`y >= 128`) of the masked branch is zeroed in `[0, 1]` space before
    /// `[-1, 1]` normalization, matching `musetalk_mlx/pipeline_mlx.py::preprocess_img`.
    ///
    /// # Errors
    ///
    /// Returns [`MuseTalkError::InvalidInput`] if `faces_rgb_01` is not `[N, 256, 256, 3]`.
    pub fn encode_avatar_latents_256(
        &self,
        faces_rgb_01: &Array,
        micro_batch: usize,
    ) -> Result<Array> {
        let s = faces_rgb_01.shape();
        if s.len() != 4 || s[1] != 256 || s[2] != 256 || s[3] != 3 {
            return Err(MuseTalkError::InvalidInput {
                reason: format!("expected [N, 256, 256, 3] RGB faces in [0,1], got {s:?}"),
            });
        }
        let n = s[0];
        let f16_faces = if faces_rgb_01.dtype() == Dtype::Float16 {
            faces_rgb_01.clone()
        } else {
            faces_rgb_01.as_dtype(Dtype::Float16)?
        };

        // Upper half kept, lower half zeroed before mapping [0, 1] -> [-1, 1]
        let upper = f16_faces.index((.., ..128, .., ..));
        let lower_zero = Array::zeros::<f32>(&[n, 128, 256, 3])?.as_dtype(Dtype::Float16)?;
        let masked_01 = concatenate(&[&upper, &lower_zero], 1)?;

        let two = Array::from_f32(2.0).as_dtype(Dtype::Float16)?;
        let one = Array::from_f32(1.0).as_dtype(Dtype::Float16)?;
        let masked_norm = masked_01.multiply(&two)?.subtract(&one)?;
        let ref_norm = f16_faces.multiply(&two)?.subtract(&one)?;

        let ml = self
            .vae
            .encode_scaled_mean_nhwc(&masked_norm, micro_batch)?;
        let rl = self.vae.encode_scaled_mean_nhwc(&ref_norm, micro_batch)?;
        let combined = concatenate(&[&ml, &rl], -1)?;
        combined.eval()?;
        Ok(combined)
    }

    /// Generates `[B, 256, 256, 3]` FP16 RGB faces normalized to `[0.0, 1.0]` for one batch of
    /// 8-channel NHWC latents `[B, 32, 32, 8]` and positional-encoded audio chunks `[B, 50, 384]`.
    ///
    /// # Errors
    ///
    /// Propagates U-Net or VAE errors.
    pub fn generate_faces_rgb_01(
        &self,
        latent_nhwc_8ch: &Array,
        audio_cond_pe: &Array,
        vae_micro_batch: usize,
    ) -> Result<Array> {
        let pred_latents = self.unet.forward_nhwc(latent_nhwc_8ch, audio_cond_pe)?;
        let mb = vae_micro_batch.max(1);
        let b = usize::try_from(latent_nhwc_8ch.shape()[0]).unwrap_or(0);
        if b > mb {
            // Materialize once before splitting into multiple VAE decode micro-batches.
            pred_latents.eval()?;
        }

        let decoded = self.vae.decode_scaled_nhwc(&pred_latents, mb)?;
        let half = Array::from_f32(0.5).as_dtype(Dtype::Float16)?;
        let rgb = decoded.multiply(&half)?.add(&half)?;
        let zero = Array::from_f32(0.0).as_dtype(Dtype::Float16)?;
        let one = Array::from_f32(1.0).as_dtype(Dtype::Float16)?;
        let clamped = clip(&rgb, (zero, one))?;
        clamped.eval()?;
        Ok(clamped)
    }

    /// Convenience wrapper using [`DEFAULT_MICRO_BATCH_256`] for VAE streaming.
    ///
    /// # Errors
    ///
    /// Propagates U-Net or VAE errors.
    pub fn generate_faces_default(
        &self,
        latent_nhwc_8ch: &Array,
        audio_cond_pe: &Array,
    ) -> Result<Array> {
        self.generate_faces_rgb_01(latent_nhwc_8ch, audio_cond_pe, DEFAULT_MICRO_BATCH_256)
    }
}
