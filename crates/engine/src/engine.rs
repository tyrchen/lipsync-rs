//! Unified [`LipSyncEngine`] facade managing shared VAE + Whisper weights, lazy engine
//! loading, optional native Core ML GFPGAN 512px face restoration, `.avatar` preparation,
//! and end-to-end GPU VideoToolbox rendering.

use std::{
    path::{Path, PathBuf},
    rc::Rc,
    time::Instant,
};

use half::f16;
use lipsync_rs_audio::{WhisperEncoder, load_wav_16k_mono};
use lipsync_rs_core::{
    AvatarManifest, EngineKind, EnhanceMode, OutputSpec, ReferenceFramePolicy, RenderConfig,
};
use lipsync_rs_coreml_face::GfpganCoreMlEnhancer;
use lipsync_rs_latentsync::{
    DEFAULT_CHUNK_FRAMES, LatentSyncPipeline, LatentSyncSampleConfig, LatentSyncUnet3d,
};
use lipsync_rs_musetalk::{
    DEFAULT_GFPGAN_BATCH_SIZE, DEFAULT_UNET_BATCH_SIZE, GfpganMlxEnhancer, MuseTalkPipeline,
    MuseTalkUnet2d,
};
use lipsync_rs_runtime::{MemorySnapshot, NaxPolicy, RuntimeSession};
use lipsync_rs_vae::AutoencoderKl;
use lipsync_rs_video::{
    LoadedAvatar, PrepareAvatarOptions, VideoWriter, compose_frame_rgba_array, output_dimensions,
    prepare_avatar, resize_rgb_bilinear, scale_affine_out, upscale_mask_2x_f16,
};
use mlx_rs::{
    Array,
    ops::{
        broadcast_to,
        indexing::{IndexOp, take_axis},
    },
    transforms::eval as mlx_eval_batch,
};
use serde::{Deserialize, Serialize};
use tracing::debug;

use crate::error::{EngineError, Result};

/// File paths to local safetensors and Core ML model weights for `LipSyncEngine`.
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
    /// Optional native MLX BF16 GFPGAN 512px enhancer (`gfpgan_v1.4_mlx.safetensors`).
    /// When present, preferred over Core ML for 4x-6x batched GPU throughput with zero CPU copies.
    #[serde(default)]
    pub gfpgan_mlx: Option<PathBuf>,
    /// Optional Core ML GFPGAN 512px enhancer (`GFPGAN.mlmodelc` or `GFPGAN.mlpackage`).
    #[serde(default)]
    pub gfpgan_coreml: Option<PathBuf>,
}

impl ModelPaths {
    /// Discovers standard model files under a unified models root directory containing
    /// `musetalk-1.5-fp16/`, `latentsync-1.6/`, `gfpgan-mlx/`, and/or `gfpgan-coreml/`.
    #[must_use]
    pub fn discover(models_root: &Path) -> Self {
        let mt_dir = models_root.join("musetalk-1.5-fp16");
        let ls_dir = models_root.join("latentsync-1.6");
        let gfp_mlx_dir = models_root.join("gfpgan-mlx");
        let gfp_dir = models_root.join("gfpgan-coreml");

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

        let gfp_mlx_file = gfp_mlx_dir.join("gfpgan_v1.4_mlx.safetensors");
        let gfpgan_mlx = gfp_mlx_file.exists().then_some(gfp_mlx_file);

        let gfp_c = gfp_dir.join("GFPGAN.mlmodelc");
        let gfp_p = gfp_dir.join("GFPGAN.mlpackage");
        let gfpgan_coreml = if gfp_c.exists() {
            Some(gfp_c)
        } else if gfp_p.exists() {
            Some(gfp_p)
        } else {
            None
        };

        Self {
            vae_safetensors,
            whisper_safetensors,
            musetalk_unet,
            latentsync_unet,
            gfpgan_mlx,
            gfpgan_coreml,
        }
    }

    /// Fills any unset (or missing-on-disk) optional weight paths from a freshly discovered
    /// [`ModelPaths`] without overriding explicit paths that already exist.
    pub fn merge_discovered(&mut self, discovered: Self) {
        if !self.vae_safetensors.exists() && discovered.vae_safetensors.exists() {
            self.vae_safetensors = discovered.vae_safetensors;
        }
        if !self.whisper_safetensors.exists() && discovered.whisper_safetensors.exists() {
            self.whisper_safetensors = discovered.whisper_safetensors;
        }
        if !self.musetalk_unet.as_ref().is_some_and(|p| p.exists()) {
            self.musetalk_unet = discovered.musetalk_unet;
        }
        if !self.latentsync_unet.as_ref().is_some_and(|p| p.exists()) {
            self.latentsync_unet = discovered.latentsync_unet;
        }
        if !self.gfpgan_mlx.as_ref().is_some_and(|p| p.exists()) {
            self.gfpgan_mlx = discovered.gfpgan_mlx;
        }
        if !self.gfpgan_coreml.as_ref().is_some_and(|p| p.exists()) {
            self.gfpgan_coreml = discovered.gfpgan_coreml;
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
/// over a single shared VAE + Whisper instance, plus optional native Core ML GFPGAN 512px
/// enhancement.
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
    gfpgan_mlx: Option<GfpganMlxEnhancer>,
    gfpgan: Option<GfpganCoreMlEnhancer>,
}

impl LipSyncEngine {
    /// Initializes the Apple Silicon Metal runtime and loads the shared `sd-vae-ft-mse` and
    /// `whisper-tiny` encoders (~175 MiB total). Engine U-Nets and GFPGAN load lazily on first use.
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
            gfpgan_mlx: None,
            gfpgan: None,
        })
    }

    /// Returns the active runtime session metadata (hardware, NAX status, memory limits).
    #[must_use]
    pub const fn runtime(&self) -> &RuntimeSession {
        &self.runtime
    }

    /// Updates discovered model weight paths at runtime (for example after an on-demand model
    /// download completes) so newly installed engines or enhancers load lazily without restart.
    pub fn update_paths(&mut self, paths: ModelPaths) {
        self.paths = paths;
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

    /// Drops loaded U-Net and GFPGAN weights and clears the MLX allocator cache to reclaim
    /// unified memory while keeping the lightweight shared VAE + Whisper ready.
    pub fn unload_unets(&mut self) {
        self.musetalk = None;
        self.latentsync = None;
        self.gfpgan_mlx = None;
        self.gfpgan = None;
        let _ = mlx_rs::memory::clear_cache();
        debug!("unloaded U-Net/enhancer weights and cleared MLX cache");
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

        let t_avatar = Instant::now();
        let samples_16k = load_wav_16k_mono(audio_wav)?;
        // Decode only the needed prefix of `source_frames.mov` when narration is shorter than
        // the `.avatar` loop (assuming 25 fps with 4-frame safety margin).
        let est_frames = ((samples_16k.duration_secs() * 25.0).ceil() as usize) + 4;
        let avatar = LoadedAvatar::open_for_frames(avatar_dir, Some(est_frames))?;
        let avatar_ms = t_avatar.elapsed().as_millis() as u64;
        let manifest = avatar.manifest();
        let fps = manifest.fps.get();
        let bg_w = manifest.width.get();
        let bg_h = manifest.height.get();
        let (out_w, out_h) = output_dimensions(bg_w, bg_h, output_spec.layout);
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

        let t_finish = Instant::now();
        writer.finish()?;
        let finish_ms = t_finish.elapsed().as_millis() as u64;
        let wall_ms = t_start.elapsed().as_millis() as u64;
        let duration_secs = (frames_rendered as f64) / f64::from(fps);
        let eff_fps = if wall_ms > 0 {
            (frames_rendered as f64) / ((wall_ms as f64) / 1000.0)
        } else {
            0.0
        };
        let peak_memory_bytes = MemorySnapshot::capture().map(|m| m.peak_bytes).unwrap_or(0);

        debug!(
            engine = ?config.engine,
            frames = frames_rendered,
            wall_ms,
            avatar_ms,
            finish_ms,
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

    fn ensure_musetalk(&mut self) -> Result<()> {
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
        Ok(())
    }

    fn ensure_latentsync(&mut self) -> Result<()> {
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
        Ok(())
    }

    fn ensure_gfpgan(&mut self) -> Result<()> {
        if self.gfpgan_mlx.is_some() || self.gfpgan.is_some() {
            return Ok(());
        }
        if let Some(mlx_path) = self.paths.gfpgan_mlx.as_ref() {
            debug!(path = %mlx_path.display(), "loading native MLX BF16 GFPGAN 512px face enhancer");
            self.gfpgan_mlx = Some(GfpganMlxEnhancer::from_safetensors(mlx_path)?);
            return Ok(());
        }
        let path =
            self.paths
                .gfpgan_coreml
                .as_ref()
                .ok_or_else(|| EngineError::MissingModelWeights {
                    engine: "GFPGAN (MLX or Core ML)",
                    expected: PathBuf::from("gfpgan-mlx/gfpgan_v1.4_mlx.safetensors"),
                })?;
        debug!(path = %path.display(), "loading Core ML GFPGAN 512px face enhancer");
        self.gfpgan = Some(GfpganCoreMlEnhancer::load(path)?);
        Ok(())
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
        let anchor = avatar.anchor_pose();

        let gfpgan_opts = match config.enhance {
            EnhanceMode::GfpganCoreMl {
                blend,
                cas_strength,
            } => Some((blend, cas_strength)),
            _ => None,
        };
        let cas_strength = match config.enhance {
            EnhanceMode::LumaCas { strength } => strength,
            EnhanceMode::GfpganCoreMl { cas_strength, .. } => cas_strength,
            _ => 0.0,
        };

        self.ensure_musetalk()?;
        if gfpgan_opts.is_some() {
            self.ensure_gfpgan()?;
        }

        let pipe = self
            .musetalk
            .as_ref()
            .ok_or_else(|| EngineError::MissingModelWeights {
                engine: "MuseTalk 1.5",
                expected: PathBuf::from("musetalk-1.5-fp16/unet.safetensors"),
            })?;
        let gfpgan_mlx = self.gfpgan_mlx.as_ref();
        let gfpgan = self.gfpgan.as_ref();

        let t_aud = Instant::now();
        let audio_cond = pipe.encode_audio_16k_tuned(
            samples_16k,
            fps,
            config.lip_intensity,
            config.temporal_smooth,
        )?;
        let audio_ms = t_aud.elapsed().as_millis() as u64;
        let total_frames = audio_cond.shape()[0] as usize;
        let mut infer_ms: u64 = 0;
        let mut gfpgan_ms: u64 = 0;
        let mut compose_ms: u64 = 0;

        let mut start = 0;
        while start < total_frames {
            let end = (start + DEFAULT_UNET_BATCH_SIZE).min(total_frames);
            let batch_indices: Vec<i32> = (start..end)
                .map(|t| avatar.ping_pong_frame(t) as i32)
                .collect();
            let idx_arr = Array::from_slice(&batch_indices, &[batch_indices.len() as i32]);
            let lat_batch = take_axis(latents_256, &idx_arr, 0)?;
            let aud_batch = audio_cond.index((start as i32..end as i32, .., ..));

            let t_inf = Instant::now();
            let faces = pipe.generate_faces_rgb_01(
                &lat_batch,
                &aud_batch,
                config.vae_decode_batch as usize,
            )?;
            infer_ms += t_inf.elapsed().as_millis() as u64;

            // When native MLX BF16 GFPGAN is loaded, enhance the entire batch directly on GPU
            // with zero CPU round-trips or CVPixelBuffer conversions!
            let t_gfp = Instant::now();
            let enhanced_512_batch =
                if let (Some((blend, _)), Some(enhancer_mlx)) = (gfpgan_opts, gfpgan_mlx) {
                    Some(enhancer_mlx.enhance_batch_256_to_512_f16(
                        &faces,
                        blend,
                        DEFAULT_GFPGAN_BATCH_SIZE,
                    )?)
                } else {
                    None
                };
            gfpgan_ms += t_gfp.elapsed().as_millis() as u64;

            // Enqueue all compositing kernels for this batch and flush in ONE Metal submission!
            let t_cmp = Instant::now();
            let mut batch_rgba_arrays = Vec::with_capacity(batch_indices.len());
            for (bi, &src_i32) in batch_indices.iter().enumerate() {
                let src_idx = src_i32 as usize;
                let mask_256 = avatar.mask_256(src_idx, config.mask_mode);
                let m256 = avatar.affine_256(src_idx);

                let rgba_arr = if let Some(ref faces_512) = enhanced_512_batch {
                    let face_512 = faces_512.index((bi as i32, .., .., ..));
                    let mask_512 = upscale_mask_2x_f16(&mask_256)?;
                    let m512 = scale_affine_out(m256, 2.0, 2.0);
                    compose_frame_rgba_array(
                        avatar.bg_frame_rgb24(src_idx),
                        bg_w,
                        bg_h,
                        &face_512,
                        &mask_512,
                        m512,
                        m256,
                        avatar.bbox(src_idx),
                        anchor,
                        config.stabilize,
                        cas_strength,
                        output_spec.layout,
                    )?
                } else if let (Some((blend, _)), Some(enhancer)) = (gfpgan_opts, gfpgan) {
                    let face_256 = faces.index((bi as i32, .., .., ..));
                    let face_512 = enhance_face_256_to_512_f16(&face_256, enhancer, blend)?;
                    let mask_512 = upscale_mask_2x_f16(&mask_256)?;
                    let m512 = scale_affine_out(m256, 2.0, 2.0);
                    compose_frame_rgba_array(
                        avatar.bg_frame_rgb24(src_idx),
                        bg_w,
                        bg_h,
                        &face_512,
                        &mask_512,
                        m512,
                        m256,
                        avatar.bbox(src_idx),
                        anchor,
                        config.stabilize,
                        cas_strength,
                        output_spec.layout,
                    )?
                } else {
                    let face_256 = faces.index((bi as i32, .., .., ..));
                    compose_frame_rgba_array(
                        avatar.bg_frame_rgb24(src_idx),
                        bg_w,
                        bg_h,
                        &face_256,
                        &mask_256,
                        m256,
                        m256,
                        avatar.bbox(src_idx),
                        anchor,
                        config.stabilize,
                        cas_strength,
                        output_spec.layout,
                    )?
                };
                batch_rgba_arrays.push(rgba_arr);
            }
            mlx_eval_batch(batch_rgba_arrays.iter())?;
            for arr in batch_rgba_arrays {
                writer.write_rgba_frame_owned(arr.as_slice::<u8>().to_vec())?;
            }
            compose_ms += t_cmp.elapsed().as_millis() as u64;
            start = end;
        }
        debug!(
            frames = total_frames,
            audio_ms, infer_ms, gfpgan_ms, compose_ms, "musetalk stage breakdown"
        );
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
        let anchor = avatar.anchor_pose();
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
            deepcache_interval: config.deepcache_interval,
        };

        self.ensure_latentsync()?;
        let pipe = self
            .latentsync
            .as_ref()
            .ok_or_else(|| EngineError::MissingModelWeights {
                engine: "LatentSync 1.6",
                expected: PathBuf::from("latentsync-1.6/latentsync_unet_mlx.safetensors"),
            })?;
        let audio_cond = pipe.encode_audio_16k_tuned(
            samples_16k,
            fps,
            config.lip_intensity,
            config.temporal_smooth,
        )?;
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

            let mut chunk_rgba_arrays = Vec::with_capacity(chunk_indices.len());
            for (bi, &src_i32) in chunk_indices.iter().enumerate() {
                let src_idx = src_i32 as usize;
                let face = faces.index((bi as i32, .., .., ..));
                let rgba_arr = compose_frame_rgba_array(
                    avatar.bg_frame_rgb24(src_idx),
                    bg_w,
                    bg_h,
                    &face,
                    avatar.paste_mask_512(),
                    avatar.affine_512(src_idx),
                    avatar.affine_256(src_idx),
                    avatar.bbox(src_idx),
                    anchor,
                    config.stabilize,
                    cas_strength,
                    output_spec.layout,
                )?;
                chunk_rgba_arrays.push(rgba_arr);
            }
            mlx_eval_batch(chunk_rgba_arrays.iter())?;
            for arr in chunk_rgba_arrays {
                writer.write_rgba_frame_owned(arr.as_slice::<u8>().to_vec())?;
            }
            start = end;
        }
        Ok(total_frames)
    }
}

/// Runs native Core ML GFPGAN 512px restoration on a `[256, 256, 3]` FP16 face in `[0, 1]` and
/// blends the restored 512x512 RGB output with a bilinearly upscaled 512x512 copy of the input.
fn enhance_face_256_to_512_f16(
    face_256_f16: &Array,
    enhancer: &GfpganCoreMlEnhancer,
    blend: f32,
) -> Result<Array> {
    face_256_f16.eval()?;
    let rgb256: Vec<u8> = face_256_f16
        .as_slice::<f16>()
        .iter()
        .map(|v| (v.to_f32().clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect();
    let gfp512 = enhancer.enhance_rgb24_to_512(&rgb256, 256, 256)?;

    let inv = 1.0_f32 / 255.0_f32;
    let out_f16: Vec<f16> = if blend >= 1.0 - 1e-4 {
        gfp512
            .into_iter()
            .map(|v| f16::from_f32(f32::from(v) * inv))
            .collect()
    } else {
        let base512 = resize_rgb_bilinear(&rgb256, 256, 256, 512, 512);
        let k = blend.clamp(0.0, 1.0);
        let ik = 1.0 - k;
        gfp512
            .iter()
            .zip(base512.iter())
            .map(|(&g, &b)| f16::from_f32((f32::from(g) * k + f32::from(b) * ik) * inv))
            .collect()
    };

    Ok(Array::from_slice(&out_f16, &[512, 512, 3]))
}
