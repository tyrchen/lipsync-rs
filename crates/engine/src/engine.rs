//! Unified [`LipSyncEngine`] facade managing shared VAE + Whisper weights, lazy engine
//! loading, `.avatar` preparation, and end-to-end GPU VideoToolbox rendering.

use std::{
    path::{Path, PathBuf},
    rc::Rc,
    time::Instant,
};

use lipsync_rs_audio::{WhisperEncoder, load_wav_16k_mono};
use lipsync_rs_core::{
    AvatarManifest, EngineKind, EnhanceMode, OutputSpec, ReferenceFramePolicy, RenderConfig,
};
use lipsync_rs_latentsync::{
    DEFAULT_CHUNK_FRAMES, LatentSyncPipeline, LatentSyncSampleConfig, LatentSyncUnet3d,
};
use lipsync_rs_musetalk::{DEFAULT_UNET_BATCH_SIZE, MuseTalkPipeline, MuseTalkUnet2d};
use lipsync_rs_runtime::{MemorySnapshot, NaxPolicy, RuntimeSession};
use lipsync_rs_vae::AutoencoderKl;
use lipsync_rs_video::{
    LoadedAvatar, PrepareAvatarOptions, VideoWriter, compose_frame_rgba, output_dimensions,
    prepare_avatar,
};
use mlx_rs::{
    Array,
    ops::{
        broadcast_to,
        indexing::{IndexOp, take_axis},
    },
};
use serde::{Deserialize, Serialize};
use tracing::info;

use crate::error::{EngineError, Result};

/// File paths to local safetensors model weights for `LipSyncEngine`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelPaths {
    /// Shared `sd-vae-ft-mse` safetensors file (`vae.safetensors` or `vae_mlx.safetensors`).
    pub vae_safetensors: PathBuf,
    /// Shared Whisper-tiny encoder safetensors file (`whisper_encoder.safetensors`).
    pub whisper_safetensors: PathBuf,
    /// Optional MuseTalk 1.5 2D U-Net safetensors file (`unet.safetensors`).
    pub musetalk_unet: Option<PathBuf>,
    /// Optional LatentSync 1.6 3D U-Net safetensors file (`latentsync_unet_mlx.safetensors`).
    pub latentsync_unet: Option<PathBuf>,
}

impl ModelPaths {
    /// Discovers standard model files under a unified models root directory containing
    /// `musetalk-1.5-fp16/` and/or `latentsync-1.6/`.
    #[must_use]
    pub fn discover(models_root: &Path) -> Self {
        let mt_dir = models_root.join("musetalk-1.5-fp16");
        let ls_dir = models_root.join("latentsync-1.6");

        let vae_mt = mt_dir.join("vae.safetensors");
        let vae_ls = ls_dir.join("vae_mlx.safetensors");
        let vae_safetensors = if vae_mt.exists() {
            vae_mt
        } else if vae_ls.exists() {
            vae_ls
        } else {
            models_root.join("vae.safetensors")
        };

        let whisper_mt = mt_dir.join("whisper_encoder.safetensors");
        let whisper_safetensors = if whisper_mt.exists() {
            whisper_mt
        } else {
            models_root.join("whisper_encoder.safetensors")
        };

        let mt_unet = mt_dir.join("unet.safetensors");
        let musetalk_unet = mt_unet.exists().then_some(mt_unet);

        let ls_unet = ls_dir.join("latentsync_unet_mlx.safetensors");
        let latentsync_unet = ls_unet.exists().then_some(ls_unet);

        Self {
            vae_safetensors,
            whisper_safetensors,
            musetalk_unet,
            latentsync_unet,
        }
    }
}

/// Summary statistics returned after a completed video render.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RenderStats {
    /// Engine that executed the render.
    pub engine: EngineKind,
    /// Output video file path.
    pub output_path: PathBuf,
    /// Total rendered frames at 25 fps.
    pub frames_rendered: usize,
    /// Rendered video duration in seconds.
    pub duration_secs: f64,
    /// Total end-to-end wall time in milliseconds.
    pub wall_ms: u64,
    /// Effective end-to-end rendering speed in frames per second.
    pub fps: f64,
    /// Output frame width in pixels.
    pub output_width: u32,
    /// Output frame height in pixels.
    pub output_height: u32,
    /// Peak MLX GPU memory observed after the render (bytes).
    pub peak_memory_bytes: usize,
}

/// Unified Apple Silicon lip-sync engine supporting both MuseTalk 1.5 V2 and LatentSync 1.6
/// over a single shared VAE + Whisper instance.
///
/// Because MLX `Array` is `!Send`, instantiate and keep `LipSyncEngine` on a single dedicated
/// GPU worker thread (as `lipsync-rs-server` does via its GPU Actor).
#[derive(Debug)]
pub struct LipSyncEngine {
    runtime: RuntimeSession,
    paths: ModelPaths,
    vae: Rc<AutoencoderKl>,
    whisper: Rc<WhisperEncoder>,
    musetalk: Option<MuseTalkPipeline>,
    latentsync: Option<LatentSyncPipeline>,
}

impl LipSyncEngine {
    /// Initializes the Apple Silicon Metal runtime and loads the shared `sd-vae-ft-mse` and
    /// `whisper-tiny` encoders (~175 MiB total). Engine U-Nets load lazily on first use.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] if NAX/runtime initialization or shared weight loading fails.
    pub fn new(paths: ModelPaths, nax_policy: NaxPolicy) -> Result<Self> {
        let runtime = RuntimeSession::initialize(nax_policy, None, None)?;
        let vae = Rc::new(AutoencoderKl::from_safetensors(&paths.vae_safetensors)?);
        let whisper = Rc::new(WhisperEncoder::load(&paths.whisper_safetensors)?);
        Ok(Self {
            runtime,
            paths,
            vae,
            whisper,
            musetalk: None,
            latentsync: None,
        })
    }

    /// Returns the active runtime session metadata (hardware, NAX status, memory limits).
    #[must_use]
    pub const fn runtime(&self) -> &RuntimeSession {
        &self.runtime
    }

    /// Returns which engines currently have their U-Net loaded in unified memory.
    #[must_use]
    pub fn loaded_engines(&self) -> Vec<EngineKind> {
        let mut out = Vec::new();
        if self.musetalk.is_some() {
            out.push(EngineKind::MuseTalkV15);
        }
        if self.latentsync.is_some() {
            out.push(EngineKind::LatentSyncV16);
        }
        out
    }

    /// Drops loaded U-Net weights and clears the MLX allocator cache to reclaim unified memory
    /// while keeping the lightweight shared VAE + Whisper ready.
    pub fn unload_unets(&mut self) {
        self.musetalk = None;
        self.latentsync = None;
        let _ = mlx_rs::memory::clear_cache();
        info!("unloaded U-Net weights and cleared MLX cache");
    }

    /// Runs offline Core ML face tracking and streaming VAE pre-encoding on `source_video`,
    /// writing a portable `.avatar` snapshot directory.
    ///
    /// # Errors
    ///
    /// Propagates [`lipsync_rs_video::VideoError`].
    pub fn prepare_avatar(
        &self,
        source_video: &Path,
        output_dir: &Path,
        opts: &PrepareAvatarOptions,
    ) -> Result<AvatarManifest> {
        Ok(prepare_avatar(source_video, output_dir, &self.vae, opts)?)
    }

    /// Renders a lip-synced video (full-frame or transparent circular/rounded-rect PiP) from a
    /// prepared `.avatar` snapshot and a WAV narration file.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] if config validation fails, required weights/latents are absent,
    /// or GPU rendering / VideoToolbox encoding fails.
    pub fn render(
        &mut self,
        avatar_dir: &Path,
        audio_wav: &Path,
        output_video: &Path,
        config: &RenderConfig,
        output_spec: &OutputSpec,
    ) -> Result<RenderStats> {
        config.validate()?;
        let t_start = Instant::now();

        let avatar = LoadedAvatar::open(avatar_dir)?;
        let manifest = avatar.manifest();
        let fps = manifest.fps.get();
        let bg_w = manifest.width.get();
        let bg_h = manifest.height.get();
        let (out_w, out_h) = output_dimensions(bg_w, bg_h, output_spec.layout);

        let samples_16k = load_wav_16k_mono(audio_wav)?;
        let mut writer = VideoWriter::start(
            output_video,
            out_w,
            out_h,
            fps,
            output_spec.codec,
            Some(audio_wav),
        )?;

        let frames_rendered = match config.engine {
            EngineKind::MuseTalkV15 => self.render_musetalk(
                &avatar,
                &samples_16k.samples,
                config,
                output_spec,
                &mut writer,
            )?,
            EngineKind::LatentSyncV16 => self.render_latentsync(
                &avatar,
                &samples_16k.samples,
                config,
                output_spec,
                &mut writer,
            )?,
        };

        writer.finish()?;
        let wall_ms = t_start.elapsed().as_millis() as u64;
        let duration_secs = (frames_rendered as f64) / f64::from(fps);
        let eff_fps = if wall_ms > 0 {
            (frames_rendered as f64) / ((wall_ms as f64) / 1000.0)
        } else {
            0.0
        };
        let peak_memory_bytes = MemorySnapshot::capture().map(|m| m.peak_bytes).unwrap_or(0);

        info!(
            engine = ?config.engine,
            frames = frames_rendered,
            wall_ms,
            fps = format_args!("{eff_fps:.2}"),
            output = %output_video.display(),
            "lip-sync render complete"
        );

        Ok(RenderStats {
            engine: config.engine,
            output_path: output_video.to_path_buf(),
            frames_rendered,
            duration_secs,
            wall_ms,
            fps: eff_fps,
            output_width: out_w,
            output_height: out_h,
            peak_memory_bytes,
        })
    }

    fn ensure_musetalk(&mut self) -> Result<&MuseTalkPipeline> {
        if self.musetalk.is_none() {
            let unet_path = self.paths.musetalk_unet.as_ref().ok_or_else(|| {
                EngineError::MissingModelWeights {
                    engine: "MuseTalk 1.5",
                    expected: PathBuf::from("musetalk-1.5-fp16/unet.safetensors"),
                }
            })?;
            let unet = MuseTalkUnet2d::from_safetensors(unet_path)?;
            self.musetalk = Some(MuseTalkPipeline::new(
                unet,
                Rc::clone(&self.vae),
                Rc::clone(&self.whisper),
            ));
        }
        self.musetalk
            .as_ref()
            .ok_or_else(|| EngineError::MissingModelWeights {
                engine: "MuseTalk 1.5",
                expected: PathBuf::from("musetalk-1.5-fp16/unet.safetensors"),
            })
    }

    fn ensure_latentsync(&mut self) -> Result<&LatentSyncPipeline> {
        if self.latentsync.is_none() {
            let unet_path = self.paths.latentsync_unet.as_ref().ok_or_else(|| {
                EngineError::MissingModelWeights {
                    engine: "LatentSync 1.6",
                    expected: PathBuf::from("latentsync-1.6/latentsync_unet_mlx.safetensors"),
                }
            })?;
            let unet = LatentSyncUnet3d::from_safetensors(unet_path)?;
            self.latentsync = Some(LatentSyncPipeline::new(
                unet,
                Rc::clone(&self.vae),
                Rc::clone(&self.whisper),
            ));
        }
        self.latentsync
            .as_ref()
            .ok_or_else(|| EngineError::MissingModelWeights {
                engine: "LatentSync 1.6",
                expected: PathBuf::from("latentsync-1.6/latentsync_unet_mlx.safetensors"),
            })
    }

    fn render_musetalk(
        &mut self,
        avatar: &LoadedAvatar,
        samples_16k: &[f32],
        config: &RenderConfig,
        output_spec: &OutputSpec,
        writer: &mut VideoWriter,
    ) -> Result<usize> {
        let latents_256 =
            avatar
                .latents_256()
                .ok_or_else(|| lipsync_rs_video::VideoError::InvalidAvatar {
                    path: avatar.root().to_path_buf(),
                    reason: "avatar snapshot was prepared without latents_256.safetensors"
                        .to_owned(),
                })?;
        let fps = avatar.manifest().fps.get();
        let bg_w = avatar.manifest().width.get();
        let bg_h = avatar.manifest().height.get();
        let cas_strength = match config.enhance {
            EnhanceMode::LumaCas { strength } => strength,
            _ => 0.0,
        };

        let pipe = self.ensure_musetalk()?;
        let audio_cond = pipe.encode_audio_16k(samples_16k, fps)?;
        let total_frames = audio_cond.shape()[0] as usize;

        let mut start = 0;
        while start < total_frames {
            let end = (start + DEFAULT_UNET_BATCH_SIZE).min(total_frames);
            let batch_indices: Vec<i32> = (start..end)
                .map(|t| avatar.ping_pong_frame(t) as i32)
                .collect();
            let idx_arr = Array::from_slice(&batch_indices, &[batch_indices.len() as i32]);
            let lat_batch = take_axis(latents_256, &idx_arr, 0)?;
            let aud_batch = audio_cond.index((start as i32..end as i32, .., ..));

            let faces = pipe.generate_faces_rgb_01(
                &lat_batch,
                &aud_batch,
                config.vae_decode_batch as usize,
            )?;

            for (bi, &src_i32) in batch_indices.iter().enumerate() {
                let src_idx = src_i32 as usize;
                let face = faces.index((bi as i32, .., .., ..));
                let jaw_mask = avatar.jaw_mask_256(src_idx);
                let rgba = compose_frame_rgba(
                    avatar.bg_frame_rgb24(src_idx),
                    bg_w,
                    bg_h,
                    &face,
                    &jaw_mask,
                    avatar.affine_256(src_idx),
                    avatar.bbox(src_idx),
                    cas_strength,
                    output_spec.layout,
                )?;
                writer.write_rgba_frame(&rgba)?;
            }
            start = end;
        }
        Ok(total_frames)
    }

    fn render_latentsync(
        &mut self,
        avatar: &LoadedAvatar,
        samples_16k: &[f32],
        config: &RenderConfig,
        output_spec: &OutputSpec,
        writer: &mut VideoWriter,
    ) -> Result<usize> {
        let cache =
            avatar
                .latents_512()
                .ok_or_else(|| lipsync_rs_video::VideoError::InvalidAvatar {
                    path: avatar.root().to_path_buf(),
                    reason: "avatar snapshot was prepared without latents_512.safetensors"
                        .to_owned(),
                })?;
        let fps = avatar.manifest().fps.get();
        let bg_w = avatar.manifest().width.get();
        let bg_h = avatar.manifest().height.get();
        let cas_strength = match config.enhance {
            EnhanceMode::LumaCas { strength } => strength,
            _ => 0.0,
        };

        let sample_cfg = LatentSyncSampleConfig {
            sampler: config.sampler,
            num_steps: config.steps as usize,
            guidance: config.guidance,
            seed: config.seed,
            vae_micro_batch: config.vae_decode_batch as usize,
        };

        let pipe = self.ensure_latentsync()?;
        let audio_cond = pipe.encode_audio_16k(samples_16k, fps)?;
        let total_frames = audio_cond.shape()[0] as usize;
        let shared_noise = LatentSyncPipeline::sample_shared_noise(config.seed, 64)?;

        let mut start = 0;
        while start < total_frames {
            let end = (start + DEFAULT_CHUNK_FRAMES).min(total_frames);
            let f_len = end - start;
            let chunk_indices: Vec<i32> = (start..end)
                .map(|t| avatar.ping_pong_frame(t) as i32)
                .collect();
            let idx_arr = Array::from_slice(&chunk_indices, &[f_len as i32]);

            let masked_chunk = take_axis(&cache.masked_latents_512, &idx_arr, 0)?;
            let ref_chunk = match config.reference_policy {
                ReferenceFramePolicy::NeutralSnapshotFrame => {
                    broadcast_to(&cache.neutral_ref_512, &[f_len as i32, 64, 64, 4])?
                }
                ReferenceFramePolicy::SameTimestampFrame => {
                    take_axis(&cache.ref_latents_512, &idx_arr, 0)?
                }
                _ => broadcast_to(&cache.neutral_ref_512, &[f_len as i32, 64, 64, 4])?,
            };
            let aud_chunk = audio_cond.index((start as i32..end as i32, .., ..));

            let faces = pipe.generate_chunk_rgb_01(
                &masked_chunk,
                &ref_chunk,
                &cache.mask_latent_64,
                &aud_chunk,
                &shared_noise,
                sample_cfg,
            )?;

            for (bi, &src_i32) in chunk_indices.iter().enumerate() {
                let src_idx = src_i32 as usize;
                let face = faces.index((bi as i32, .., .., ..));
                let rgba = compose_frame_rgba(
                    avatar.bg_frame_rgb24(src_idx),
                    bg_w,
                    bg_h,
                    &face,
                    avatar.paste_mask_512(),
                    avatar.affine_512(src_idx),
                    avatar.bbox(src_idx),
                    cas_strength,
                    output_spec.layout,
                )?;
                writer.write_rgba_frame(&rgba)?;
            }
            start = end;
        }
        Ok(total_frames)
    }
}
