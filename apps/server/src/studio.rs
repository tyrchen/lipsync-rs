//! Local Studio data management, FFmpeg media transcoding, async job tracking, and clip history.

use std::{
    cmp::Reverse,
    num::NonZeroU32,
    path::{Path, PathBuf},
    sync::{
        Arc, RwLock,
        atomic::{AtomicU64, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};

use lipsync_rs_core::{
    AvatarManifest, EngineKind, EnhanceMode, GuidanceSchedule, OutputSpec, PipLayout, RenderConfig,
    SamplerKind, VideoCodec,
};
use lipsync_rs_engine::ModelPaths;
use serde::{Deserialize, Serialize};
use tokio::process::Command;
use tracing::{error, info, warn};

use crate::{
    actor::{GpuActorHandle, PrepareRequest, RenderRequest},
    voxcpm::{self, VoxCpmTtsInput},
};

const MAX_RETAINED_JOBS: usize = 64;

/// Discovered engine capabilities advertised to the Studio WebUI.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelCapabilities {
    /// Whether MuseTalk 1.5 weights are available.
    pub musetalk: bool,
    /// Whether LatentSync 1.6 weights are available.
    pub latentsync: bool,
    /// Whether native MLX BF16 GFPGAN weights are available.
    pub gfpgan_mlx: bool,
    /// Whether Core ML GFPGAN weights are available.
    pub gfpgan_coreml: bool,
}

impl ModelCapabilities {
    /// Inspects resolved [`ModelPaths`] to advertise available engines/enhancers.
    #[must_use]
    pub fn from_paths(paths: &ModelPaths) -> Self {
        Self {
            musetalk: paths.musetalk_unet.as_ref().is_some_and(|p| p.exists()),
            latentsync: paths.latentsync_unet.as_ref().is_some_and(|p| p.exists()),
            gfpgan_mlx: paths.gfpgan_mlx.as_ref().is_some_and(|p| p.exists()),
            gfpgan_coreml: paths.gfpgan_coreml.as_ref().is_some_and(|p| p.exists()),
        }
    }
}

/// Summary of one prepared `.avatar` snapshot in the local Studio library.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AvatarSummary {
    /// Safe directory identifier under `<data_dir>/avatars/`.
    pub id: String,
    /// Human-readable avatar name from `manifest.json`.
    pub name: String,
    /// Source video width in pixels.
    pub width: u32,
    /// Source video height in pixels.
    pub height: u32,
    /// Frame rate in frames per second.
    pub fps: u32,
    /// Total prepared frames.
    pub frame_count: u32,
    /// Clip loop duration in seconds.
    pub duration_secs: f64,
    /// Whether 256px MuseTalk latents are cached.
    pub has_latents_256: bool,
    /// Whether 512px LatentSync latents are cached.
    pub has_latents_512: bool,
    /// Relative URL for the JPEG thumbnail.
    pub thumb_url: String,
    /// Creation timestamp (seconds since UNIX epoch).
    pub created_at_unix: u64,
}

/// Metadata persisted alongside every rendered Studio video clip (`<clip_id>.meta.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClipMetadata {
    /// Filename under `<data_dir>/outputs/` (e.g. `clip_1733800000_1.mov`).
    pub filename: String,
    /// Human-readable clip title.
    pub title: String,
    /// Avatar ID used for rendering.
    pub avatar_id: String,
    /// Avatar display name.
    pub avatar_name: String,
    /// Engine label (`musetalk-1.5`, `musetalk-1.5+gfpgan`, or `latentsync-1.6`).
    pub engine_label: String,
    /// Layout description (`circle:320`, `rounded:320x320:36`, `full`).
    pub layout_label: String,
    /// Codec identifier (`h264`, `hevc`, `hevc-alpha`, `prores4444`).
    pub codec_label: String,
    /// Whether the clip preserves an alpha channel.
    pub has_alpha: bool,
    /// Optional narration script text (when generated via `voxcpm`).
    #[serde(default)]
    pub text: Option<String>,
    /// Optional `voxcpm` voice name.
    #[serde(default)]
    pub voice: Option<String>,
    /// Output width in pixels.
    pub width: u32,
    /// Output height in pixels.
    pub height: u32,
    /// Rendered frame count.
    pub frames: usize,
    /// Video duration in seconds.
    pub duration_secs: f64,
    /// Render wall-clock time in milliseconds.
    pub wall_ms: u64,
    /// Effective render throughput in fps.
    pub fps: f64,
    /// Output file size in bytes.
    pub size_bytes: u64,
    /// Creation timestamp (seconds since UNIX epoch).
    pub created_at_unix: u64,
    /// Relative URL to stream or download the video.
    pub video_url: String,
}

/// Live asynchronous Studio background job record.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StudioJob {
    /// Unique job identifier.
    pub id: String,
    /// Job category (`"prepare"` or `"render"`).
    pub kind: String,
    /// Lifecycle status (`"queued"`, `"running"`, `"done"`, `"failed"`).
    pub status: String,
    /// Human-readable label shown in the Studio progress bar.
    pub label: String,
    /// Current stage description (`"transcoding"`, `"tts"`, `"preparing"`, `"rendering"`,
    /// `"done"`).
    pub stage: String,
    /// Job creation timestamp (UNIX milliseconds).
    pub started_at_ms: u64,
    /// Elapsed milliseconds (live while running, frozen once terminal).
    pub elapsed_ms: u64,
    /// Resulting avatar ID or clip filename once `status == "done"`.
    pub result_id: Option<String>,
    /// Rendered clip metadata when `kind == "render"` and `status == "done"`.
    pub clip: Option<ClipMetadata>,
    /// Failure message when `status == "failed"`.
    pub error: Option<String>,
}

/// Request payload for `POST /v1/studio/render`.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StudioRenderRequest {
    /// Prepared avatar ID under `<data_dir>/avatars/`.
    pub avatar_id: String,
    /// Optional uploaded/pre-synthesized audio ID under `<data_dir>/audio/`.
    #[serde(default)]
    pub audio_id: Option<String>,
    /// Optional inline `voxcpm` TTS request (synthesizes WAV first, then renders lip-sync).
    #[serde(default)]
    pub voxcpm: Option<VoxCpmTtsInput>,
    /// Target engine (`"musetalk"` or `"latentsync"`).
    #[serde(default = "default_engine_str")]
    pub engine: String,
    /// Enable GFPGAN 512px restoration on MuseTalk.
    #[serde(default)]
    pub gfpgan: bool,
    /// GFPGAN blend weight (`0.0..=1.0`, default `0.85`).
    #[serde(default = "default_gfpgan_blend")]
    pub gfpgan_blend: f32,
    /// Style preset (`"tech-talk"` or `"default"`).
    #[serde(default = "default_preset_str")]
    pub preset: String,
    /// Framing layout (`"circle"`, `"rounded"`, or `"full"`).
    #[serde(default = "default_layout_str")]
    pub layout: String,
    /// PiP diameter / square size in pixels (default `320`).
    #[serde(default = "default_pip_size")]
    pub pip_size: u32,
    /// Corner radius for `"rounded"` PiP layout (default `36`).
    #[serde(default = "default_pip_radius")]
    pub pip_radius: u32,
    /// Output codec (`"h264"`, `"hevc"`, `"hevc-alpha"`, `"prores4444"`).
    #[serde(default)]
    pub codec: Option<String>,
    /// Optional lip intensity override (`0.0..=1.0`).
    #[serde(default)]
    pub lip_intensity: Option<f32>,
    /// Optional 3-frame temporal smoothing override (`0.0..=0.45`).
    #[serde(default)]
    pub temporal_smooth: Option<f32>,
    /// Optional PiP head stabilization override (`0.0..=1.0`).
    #[serde(default)]
    pub stabilize: Option<f32>,
    /// Optional luma CAS strength override (`0.0..=1.0`).
    #[serde(default)]
    pub cas: Option<f32>,
    /// Optional LatentSync denoising steps (`4..=50`).
    #[serde(default)]
    pub steps: Option<u32>,
    /// Optional LatentSync DeepCache interval (`0` disables, default `3`).
    #[serde(default)]
    pub deepcache_interval: Option<u32>,
    /// Optional RNG seed (default `1247`).
    #[serde(default = "default_seed")]
    pub seed: u64,
    /// Optional human title for history gallery.
    #[serde(default)]
    pub title: Option<String>,
}

/// Request payload for `POST /v1/studio/avatars/import`.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImportAvatarRequest {
    /// Existing local `.avatar` directory path.
    pub source_dir: PathBuf,
    /// Optional custom ID/name override.
    #[serde(default)]
    pub name: Option<String>,
}

/// Shared application state for `lipsync-rs-server` + embedded Lipsync Studio.
#[derive(Debug)]
pub struct StudioState {
    /// Dedicated MLX GPU Actor handle.
    pub actor: GpuActorHandle,
    /// Root local data directory (`avatars/`, `outputs/`, `audio/`, `uploads/`).
    pub data_dir: PathBuf,
    /// Shared async HTTP client for local `voxcpm` requests.
    pub http: reqwest::Client,
    /// Auto-discovered or CLI-specified default `voxcpm` base URL.
    pub default_voxcpm_url: String,
    /// Discovered local weight capabilities.
    pub capabilities: ModelCapabilities,
    jobs: RwLock<Vec<StudioJob>>,
    seq: AtomicU64,
}

impl StudioState {
    /// Initializes Studio directories under `data_dir`.
    ///
    /// # Errors
    ///
    /// Returns an error if the data directories cannot be created.
    pub async fn new(
        actor: GpuActorHandle,
        data_dir: PathBuf,
        default_voxcpm_url: String,
        capabilities: ModelCapabilities,
    ) -> anyhow::Result<Arc<Self>> {
        for sub in ["avatars", "outputs", "audio", "uploads"] {
            tokio::fs::create_dir_all(data_dir.join(sub)).await?;
        }
        let http = reqwest::Client::builder()
            .user_agent("lipsync-rs-studio/0.1")
            .build()?;

        Ok(Arc::new(Self {
            actor,
            data_dir,
            http,
            default_voxcpm_url,
            capabilities,
            jobs: RwLock::new(Vec::new()),
            seq: AtomicU64::new(1),
        }))
    }

    /// Directory holding prepared `.avatar` snapshots.
    #[must_use]
    pub fn avatars_dir(&self) -> PathBuf {
        self.data_dir.join("avatars")
    }

    /// Directory holding rendered output video clips and `.meta.json` sidecars.
    #[must_use]
    pub fn outputs_dir(&self) -> PathBuf {
        self.data_dir.join("outputs")
    }

    /// Directory holding uploaded / mic-recorded / `voxcpm`-synthesized WAV narration files.
    #[must_use]
    pub fn audio_dir(&self) -> PathBuf {
        self.data_dir.join("audio")
    }

    /// Directory holding temporary uploaded source video recordings prior to preparation.
    #[must_use]
    pub fn uploads_dir(&self) -> PathBuf {
        self.data_dir.join("uploads")
    }

    /// Generates a unique monotonic ID with `prefix`.
    #[must_use]
    pub fn next_id(&self, prefix: &str) -> String {
        let n = self.seq.fetch_add(1, Ordering::Relaxed);
        let ts = now_unix_secs();
        format!("{prefix}_{ts}_{n}")
    }

    /// Registers a new job in the in-memory tracker.
    pub fn create_job(&self, kind: &str, label: String, stage: &str) -> StudioJob {
        let job = StudioJob {
            id: self.next_id("job"),
            kind: kind.to_owned(),
            status: "running".to_owned(),
            label,
            stage: stage.to_owned(),
            started_at_ms: now_unix_ms(),
            elapsed_ms: 0,
            result_id: None,
            clip: None,
            error: None,
        };
        if let Ok(mut jobs) = self.jobs.write() {
            jobs.insert(0, job.clone());
            if jobs.len() > MAX_RETAINED_JOBS {
                jobs.truncate(MAX_RETAINED_JOBS);
            }
        }
        job
    }

    /// Updates a job's current stage.
    pub fn update_job_stage(&self, job_id: &str, stage: &str) {
        if let Ok(mut jobs) = self.jobs.write()
            && let Some(job) = jobs.iter_mut().find(|j| j.id == job_id)
        {
            job.stage = stage.to_owned();
            job.elapsed_ms = now_unix_ms().saturating_sub(job.started_at_ms);
        }
    }

    /// Marks a job completed with its resulting ID and optional rendered clip metadata.
    pub fn finish_job(&self, job_id: &str, result_id: String, clip: Option<ClipMetadata>) {
        if let Ok(mut jobs) = self.jobs.write()
            && let Some(job) = jobs.iter_mut().find(|j| j.id == job_id)
        {
            job.status = "done".to_owned();
            job.stage = "done".to_owned();
            job.elapsed_ms = now_unix_ms().saturating_sub(job.started_at_ms);
            job.result_id = Some(result_id);
            job.clip = clip;
        }
    }

    /// Marks a job failed with an error message.
    pub fn fail_job(&self, job_id: &str, err: String) {
        if let Ok(mut jobs) = self.jobs.write()
            && let Some(job) = jobs.iter_mut().find(|j| j.id == job_id)
        {
            job.status = "failed".to_owned();
            job.stage = "failed".to_owned();
            job.elapsed_ms = now_unix_ms().saturating_sub(job.started_at_ms);
            job.error = Some(err);
        }
    }

    /// Returns snapshots of all recent jobs with live `elapsed_ms`.
    #[must_use]
    pub fn list_jobs(&self) -> Vec<StudioJob> {
        let now = now_unix_ms();
        self.jobs
            .read()
            .map(|jobs| {
                jobs.iter()
                    .cloned()
                    .map(|mut j| {
                        if j.status == "running" || j.status == "queued" {
                            j.elapsed_ms = now.saturating_sub(j.started_at_ms);
                        }
                        j
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Looks up one job by ID.
    #[must_use]
    pub fn get_job(&self, job_id: &str) -> Option<StudioJob> {
        let now = now_unix_ms();
        self.jobs.read().ok().and_then(|jobs| {
            jobs.iter().find(|j| j.id == job_id).cloned().map(|mut j| {
                if j.status == "running" || j.status == "queued" {
                    j.elapsed_ms = now.saturating_sub(j.started_at_ms);
                }
                j
            })
        })
    }

    /// Lists all prepared `.avatar` directories under `<data_dir>/avatars/` (newest first).
    pub async fn list_avatars(&self) -> Vec<AvatarSummary> {
        let dir = self.avatars_dir();
        let Ok(mut entries) = tokio::fs::read_dir(&dir).await else {
            return Vec::new();
        };

        let mut list = Vec::new();
        while let Ok(Some(entry)) = entries.next_entry().await {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let manifest_path = path.join("manifest.json");
            let Ok(raw) = tokio::fs::read_to_string(&manifest_path).await else {
                continue;
            };
            let Ok(manifest) = serde_json::from_str::<AvatarManifest>(&raw) else {
                continue;
            };
            let id = entry.file_name().to_string_lossy().into_owned();
            if sanitize_id(&id).is_none() {
                continue;
            }

            let thumb_path = path.join("thumb.jpg");
            if !thumb_path.exists() {
                let src_mov = path.join("source_frames.mov");
                if src_mov.exists() {
                    let _ = generate_avatar_thumbnail(&src_mov, &thumb_path).await;
                }
            }

            let created_at_unix = tokio::fs::metadata(&manifest_path)
                .await
                .and_then(|m| m.modified())
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_secs());

            let fps = manifest.fps.get();
            let frame_count = manifest.frame_count.get();
            list.push(AvatarSummary {
                thumb_url: format!("/v1/studio/avatars/{id}/thumb"),
                id,
                name: manifest.name,
                width: manifest.width.get(),
                height: manifest.height.get(),
                fps,
                frame_count,
                duration_secs: f64::from(frame_count) / f64::from(fps.max(1)),
                has_latents_256: manifest.has_latents_256,
                has_latents_512: manifest.has_latents_512,
                created_at_unix,
            });
        }

        list.sort_by_key(|a| Reverse(a.created_at_unix));
        list
    }

    /// Lists all rendered clips under `<data_dir>/outputs/` (newest first).
    pub async fn list_outputs(&self) -> Vec<ClipMetadata> {
        let dir = self.outputs_dir();
        let Ok(mut entries) = tokio::fs::read_dir(&dir).await else {
            return Vec::new();
        };

        let mut clips = Vec::new();
        while let Ok(Some(entry)) = entries.next_entry().await {
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().into_owned();
            if !name.ends_with(".meta.json") {
                continue;
            }
            let Ok(raw) = tokio::fs::read_to_string(&path).await else {
                continue;
            };
            let Ok(meta) = serde_json::from_str::<ClipMetadata>(&raw) else {
                continue;
            };
            if dir.join(&meta.filename).exists() {
                clips.push(meta);
            }
        }

        clips.sort_by_key(|c| Reverse(c.created_at_unix));
        clips
    }

    /// Spawns a background job that transcodes an uploaded/webcam video and prepares a `.avatar`.
    pub fn spawn_prepare_upload(
        self: &Arc<Self>,
        raw_bytes: Vec<u8>,
        display_name: String,
        ext_hint: String,
        deglare_glasses: bool,
        encode_256: bool,
        encode_512: bool,
    ) -> (StudioJob, String) {
        let slug = slugify_name(&display_name);
        let avatar_id = self.unique_avatar_id(&slug);
        let job = self.create_job("prepare", format!("Avatar: {display_name}"), "transcoding");
        let job_id = job.id.clone();
        let state = Arc::clone(self);
        let target_id = avatar_id.clone();

        tokio::spawn(async move {
            let safe_ext = sanitize_ext(&ext_hint).unwrap_or_else(|| "webm".to_owned());
            let raw_path = state
                .uploads_dir()
                .join(format!("{target_id}_raw.{safe_ext}"));
            let cfr_path = state.uploads_dir().join(format!("{target_id}_cfr.mov"));

            if let Err(e) = tokio::fs::write(&raw_path, &raw_bytes).await {
                state.fail_job(&job_id, format!("failed to write upload: {e}"));
                return;
            }

            if let Err(e) = transcode_webcam_to_cfr_mov(&raw_path, &cfr_path).await {
                let _ = tokio::fs::remove_file(&raw_path).await;
                state.fail_job(&job_id, e);
                return;
            }
            let _ = tokio::fs::remove_file(&raw_path).await;

            state.update_job_stage(&job_id, "preparing");
            let avatar_dir = state.avatars_dir().join(&target_id);
            let req = PrepareRequest {
                source_video: cfr_path.clone(),
                output_dir: avatar_dir.clone(),
                name: display_name,
                encode_256,
                encode_512,
                max_frames: Some(500),
                deglare_glasses,
            };

            let res = state.actor.prepare(req).await;
            let _ = tokio::fs::remove_file(&cfr_path).await;

            match res {
                Ok(_manifest) => {
                    let src_mov = avatar_dir.join("source_frames.mov");
                    let thumb_jpg = avatar_dir.join("thumb.jpg");
                    if src_mov.exists() {
                        let _ = generate_avatar_thumbnail(&src_mov, &thumb_jpg).await;
                    }
                    info!(avatar_id = %target_id, "studio avatar prepared");
                    state.finish_job(&job_id, target_id, None);
                }
                Err(err) => {
                    let _ = tokio::fs::remove_dir_all(&avatar_dir).await;
                    error!(avatar_id = %target_id, error = %err, "studio avatar prepare failed");
                    state.fail_job(&job_id, err);
                }
            }
        });

        (job, avatar_id)
    }

    /// Spawns a background job that optionally runs `voxcpm` TTS and renders a lip-sync video clip.
    ///
    /// # Errors
    ///
    /// Returns a validation error if the avatar ID or audio source is invalid.
    pub async fn spawn_render(
        self: &Arc<Self>,
        req: StudioRenderRequest,
    ) -> Result<(StudioJob, String), String> {
        let avatar_id = sanitize_id(&req.avatar_id)
            .ok_or_else(|| format!("invalid avatarId `{}`", req.avatar_id))?;
        let avatar_dir = self.avatars_dir().join(&avatar_id);
        let manifest_raw = tokio::fs::read_to_string(avatar_dir.join("manifest.json"))
            .await
            .map_err(|_| format!("avatar `{avatar_id}` not found"))?;
        let manifest: AvatarManifest = serde_json::from_str(&manifest_raw)
            .map_err(|e| format!("invalid avatar manifest: {e}"))?;

        if req.audio_id.is_none() && req.voxcpm.is_none() {
            return Err("either `audioId` or `voxcpm` narration must be provided".to_owned());
        }

        let (config, output_spec, engine_label, layout_label, codec_label) =
            build_render_config(&req)?;

        if config.engine == EngineKind::LatentSyncV16 && !manifest.has_latents_512 {
            return Err(format!(
                "avatar `{avatar_id}` was prepared without 512px LatentSync latents"
            ));
        }
        if config.engine == EngineKind::MuseTalkV15 && !manifest.has_latents_256 {
            return Err(format!(
                "avatar `{avatar_id}` was prepared without 256px MuseTalk latents"
            ));
        }

        let ext = output_spec.codec.default_extension();
        let clip_stem = self.next_id("clip");
        let filename = format!("{clip_stem}.{ext}");
        let output_video = self.outputs_dir().join(&filename);
        let initial_stage = if req.audio_id.is_none() {
            "tts"
        } else {
            "rendering"
        };
        let label = req
            .title
            .clone()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                req.voxcpm
                    .as_ref()
                    .map(|v| truncate_label(v.text.trim(), 36))
            })
            .unwrap_or_else(|| format!("{} · {}", manifest.name, engine_label));

        let job = self.create_job("render", label.clone(), initial_stage);
        let job_id = job.id.clone();
        let state = Arc::clone(self);
        let avatar_name = manifest.name;
        let result_filename = filename.clone();

        tokio::spawn(async move {
            let (audio_wav, tts_text, tts_voice) = if let Some(ref aid) = req.audio_id {
                let Some(safe_aid) = sanitize_id(aid) else {
                    state.fail_job(&job_id, format!("invalid audioId `{aid}`"));
                    return;
                };
                let p = state.audio_dir().join(format!("{safe_aid}.wav"));
                if !p.exists() {
                    state.fail_job(&job_id, format!("audio `{safe_aid}` not found"));
                    return;
                }
                let text = req.voxcpm.as_ref().map(|v| v.text.clone());
                let voice = req.voxcpm.as_ref().and_then(|v| v.voice.clone());
                (p, text, voice)
            } else if let Some(ref vox) = req.voxcpm {
                state.update_job_stage(&job_id, "tts");
                match voxcpm::synthesize_wav(&state.http, &state.default_voxcpm_url, vox).await {
                    Ok(synth) => {
                        let aid = state.next_id("tts");
                        let p = state.audio_dir().join(format!("{aid}.wav"));
                        if let Err(e) = tokio::fs::write(&p, &synth.wav_bytes).await {
                            state.fail_job(&job_id, format!("failed to save voxcpm WAV: {e}"));
                            return;
                        }
                        (p, Some(vox.text.clone()), vox.voice.clone())
                    }
                    Err(e) => {
                        state.fail_job(&job_id, e);
                        return;
                    }
                }
            } else {
                state.fail_job(&job_id, "missing audio source".to_owned());
                return;
            };

            state.update_job_stage(&job_id, "rendering");
            let render_req = RenderRequest {
                avatar_dir,
                audio_wav,
                output_video: output_video.clone(),
                config,
                output_spec,
            };

            match state.actor.render(render_req).await {
                Ok(stats) => {
                    let size_bytes = tokio::fs::metadata(&output_video)
                        .await
                        .map_or(0, |m| m.len());
                    let clip = ClipMetadata {
                        video_url: format!("/v1/studio/outputs/{result_filename}"),
                        filename: result_filename.clone(),
                        title: label,
                        avatar_id,
                        avatar_name,
                        engine_label,
                        layout_label,
                        codec_label,
                        has_alpha: output_spec.codec.supports_alpha(),
                        text: tts_text,
                        voice: tts_voice,
                        width: stats.output_width,
                        height: stats.output_height,
                        frames: stats.frames_rendered,
                        duration_secs: stats.duration_secs,
                        wall_ms: stats.wall_ms,
                        fps: stats.fps,
                        size_bytes,
                        created_at_unix: now_unix_secs(),
                    };
                    let meta_path = state.outputs_dir().join(format!("{clip_stem}.meta.json"));
                    if let Ok(json) = serde_json::to_string_pretty(&clip)
                        && let Err(e) = tokio::fs::write(&meta_path, json).await
                    {
                        warn!(error = %e, "failed to persist clip metadata");
                    }
                    info!(
                        clip = %result_filename,
                        fps = format_args!("{:.2}", stats.fps),
                        wall_ms = stats.wall_ms,
                        "studio clip rendered"
                    );
                    state.finish_job(&job_id, result_filename, Some(clip));
                }
                Err(err) => {
                    let _ = tokio::fs::remove_file(&output_video).await;
                    error!(error = %err, "studio render failed");
                    state.fail_job(&job_id, err);
                }
            }
        });

        Ok((job, filename))
    }

    fn unique_avatar_id(&self, base_slug: &str) -> String {
        let base = if base_slug.is_empty() {
            "avatar"
        } else {
            base_slug
        };
        let dir = self.avatars_dir();
        if !dir.join(base).exists() {
            return base.to_owned();
        }
        for i in 2..=999 {
            let cand = format!("{base}_{i}");
            if !dir.join(&cand).exists() {
                return cand;
            }
        }
        self.next_id(base)
    }
}

/// Validates and maps a Studio render request into `(RenderConfig, OutputSpec, labels)`.
fn build_render_config(
    req: &StudioRenderRequest,
) -> Result<(RenderConfig, OutputSpec, String, String, String), String> {
    let is_latentsync = req.engine.eq_ignore_ascii_case("latentsync")
        || req.engine.eq_ignore_ascii_case("latentsync-1.6");

    let mut config = if is_latentsync {
        RenderConfig::latentsync_default()
    } else if req.preset.eq_ignore_ascii_case("tech-talk") {
        RenderConfig::musetalk_tech_talk()
    } else {
        RenderConfig::musetalk_default()
    };

    config.seed = req.seed;

    if !is_latentsync && req.gfpgan {
        let cas_strength = req.cas.unwrap_or(0.0).clamp(0.0, 1.0);
        config.enhance = EnhanceMode::GfpganCoreMl {
            blend: req.gfpgan_blend.clamp(0.0, 1.0),
            cas_strength,
        };
    } else if let Some(cas) = req.cas {
        config.enhance = if cas <= 0.001 {
            EnhanceMode::None
        } else {
            EnhanceMode::LumaCas {
                strength: cas.clamp(0.0, 1.5),
            }
        };
    }

    if let Some(v) = req.lip_intensity {
        config.lip_intensity = v.clamp(0.0, 1.0);
    }
    if let Some(v) = req.temporal_smooth {
        config.temporal_smooth = v.clamp(0.0, 0.45);
    }
    if let Some(v) = req.stabilize {
        config.stabilize = v.clamp(0.0, 1.0);
    }
    if is_latentsync {
        if let Some(steps) = req.steps {
            config.steps = steps.clamp(4, 50);
            if let GuidanceSchedule::Dynamic {
                early_scale,
                late_scale,
                ..
            } = config.guidance
            {
                let early_steps = ((config.steps as f32) * 0.7).round().max(1.0) as u32;
                config.guidance = GuidanceSchedule::Dynamic {
                    early_steps: early_steps.min(config.steps),
                    early_scale,
                    late_scale,
                };
            }
        }
        if let Some(dc) = req.deepcache_interval {
            config.deepcache_interval = dc;
        }
        config.sampler = SamplerKind::DpmSolverPp;
    }

    config.validate().map_err(|e| e.to_string())?;

    let pip_sz = req.pip_size.clamp(128, 1080);
    let pip_nz = NonZeroU32::new(pip_sz).ok_or_else(|| "pipSize must be > 0".to_owned())?;
    let (layout, layout_label) = match req.layout.to_ascii_lowercase().as_str() {
        "circle" => (
            PipLayout::Circle { diameter: pip_nz },
            format!("circle:{pip_sz}"),
        ),
        "rounded" => (
            PipLayout::RoundedRect {
                width: pip_nz,
                height: pip_nz,
                radius: req.pip_radius.min(pip_sz / 2),
            },
            format!(
                "rounded:{pip_sz}x{pip_sz}:{}",
                req.pip_radius.min(pip_sz / 2)
            ),
        ),
        _ => (PipLayout::FullFrame, "full".to_owned()),
    };

    let default_codec = match layout {
        PipLayout::FullFrame => VideoCodec::H264,
        _ => VideoCodec::HevcAlpha,
    };
    let codec = match req.codec.as_deref().map(str::to_ascii_lowercase).as_deref() {
        Some("h264") => VideoCodec::H264,
        Some("hevc") => VideoCodec::Hevc,
        Some("hevc-alpha" | "hevcalpha") => VideoCodec::HevcAlpha,
        Some("prores4444") => VideoCodec::ProRes4444,
        _ => default_codec,
    };
    let codec_label = match codec {
        VideoCodec::H264 => "h264",
        VideoCodec::Hevc => "hevc",
        VideoCodec::HevcAlpha => "hevc-alpha",
        VideoCodec::ProRes4444 => "prores4444",
        _ => "h264",
    }
    .to_owned();

    let engine_label = if is_latentsync {
        "latentsync-1.6".to_owned()
    } else if req.gfpgan {
        "musetalk-1.5+gfpgan".to_owned()
    } else {
        "musetalk-1.5".to_owned()
    };

    Ok((
        config,
        OutputSpec::new(layout, codec),
        engine_label,
        layout_label,
        codec_label,
    ))
}

/// Transcodes any browser-recorded or uploaded video into a clean CFR 25 fps H.264 `.mov`.
pub async fn transcode_webcam_to_cfr_mov(input: &Path, output: &Path) -> Result<(), String> {
    let out = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-i",
            &input.to_string_lossy(),
            "-vf",
            "fps=25,scale='min(1280,iw)':-2",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            &output.to_string_lossy(),
        ])
        .output()
        .await
        .map_err(|e| format!("failed to run ffmpeg for video transcode: {e}"))?;

    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("ffmpeg video transcode failed: {stderr}"));
    }
    Ok(())
}

/// Transcodes any uploaded or browser-recorded audio into 48 kHz mono PCM16 WAV.
pub async fn transcode_audio_to_wav_48k(input: &Path, output: &Path) -> Result<(), String> {
    let out = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-i",
            &input.to_string_lossy(),
            "-vn",
            "-ar",
            "48000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            &output.to_string_lossy(),
        ])
        .output()
        .await
        .map_err(|e| format!("failed to run ffmpeg for audio transcode: {e}"))?;

    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("ffmpeg audio transcode failed: {stderr}"));
    }
    Ok(())
}

/// Extracts frame 0 of `source_frames.mov` into a crisp 360px JPEG thumbnail.
pub async fn generate_avatar_thumbnail(source_mov: &Path, thumb_jpg: &Path) -> Result<(), String> {
    let out = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-i",
            &source_mov.to_string_lossy(),
            "-frames:v",
            "1",
            "-vf",
            "scale=360:-2",
            "-q:v",
            "3",
            &thumb_jpg.to_string_lossy(),
        ])
        .output()
        .await
        .map_err(|e| format!("failed to run ffmpeg thumbnail: {e}"))?;

    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("ffmpeg thumbnail failed: {stderr}"));
    }
    Ok(())
}

/// Computes exact WAV duration in seconds by parsing RIFF `fmt ` and `data` chunks.
pub async fn wav_duration_secs(path: &Path) -> f64 {
    let Ok(raw) = tokio::fs::read(path).await else {
        return 0.0;
    };
    // Standard 44-byte RIFF/WAVE header fallback: parse fmt + data chunks safely.
    if raw.len() < 44 || &raw[0..4] != b"RIFF" || &raw[8..12] != b"WAVE" {
        return 0.0;
    }
    let mut byte_rate = 0_u32;
    let mut data_bytes = 0_u32;
    let mut pos = 12_usize;
    while pos + 8 <= raw.len() {
        let chunk_id = &raw[pos..pos + 4];
        let chunk_len =
            u32::from_le_bytes([raw[pos + 4], raw[pos + 5], raw[pos + 6], raw[pos + 7]]);
        let body_start = pos + 8;
        if chunk_id == b"fmt " && body_start + 12 <= raw.len() {
            byte_rate = u32::from_le_bytes([
                raw[body_start + 8],
                raw[body_start + 9],
                raw[body_start + 10],
                raw[body_start + 11],
            ]);
        } else if chunk_id == b"data" {
            data_bytes = chunk_len;
            break;
        }
        let padded = (chunk_len as usize).saturating_add(chunk_len as usize & 1);
        pos = body_start.saturating_add(padded);
    }
    if byte_rate > 0 {
        f64::from(data_bytes) / f64::from(byte_rate)
    } else {
        0.0
    }
}

/// Recursively copies a local directory (used by `/v1/studio/avatars/import`).
pub async fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), String> {
    let mut stack = vec![(src.to_path_buf(), dst.to_path_buf())];
    while let Some((cur_src, cur_dst)) = stack.pop() {
        tokio::fs::create_dir_all(&cur_dst)
            .await
            .map_err(|e| format!("failed to create {}: {e}", cur_dst.display()))?;
        let mut rd = tokio::fs::read_dir(&cur_src)
            .await
            .map_err(|e| format!("failed to read {}: {e}", cur_src.display()))?;
        while let Some(entry) = rd.next_entry().await.map_err(|e| e.to_string())? {
            let ty = entry.file_type().await.map_err(|e| e.to_string())?;
            let target = cur_dst.join(entry.file_name());
            if ty.is_dir() {
                stack.push((entry.path(), target));
            } else {
                tokio::fs::copy(entry.path(), &target)
                    .await
                    .map_err(|e| format!("failed to copy {}: {e}", target.display()))?;
            }
        }
    }
    Ok(())
}

/// Validates a safe single-segment identifier (`[a-zA-Z0-9._-]`, no leading dot or `..`).
#[must_use]
pub fn sanitize_id(raw: &str) -> Option<String> {
    let s = raw.trim();
    if s.is_empty() || s.len() > 128 || s.starts_with('.') || s.contains("..") {
        return None;
    }
    if s.chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
    {
        Some(s.to_owned())
    } else {
        None
    }
}

/// Validates a safe lowercase alphanumeric file extension (`webm`, `mov`, `mp4`, `wav`, `mp3`,
/// `m4a`).
#[must_use]
pub fn sanitize_ext(raw: &str) -> Option<String> {
    let s = raw.trim().trim_start_matches('.').to_ascii_lowercase();
    if !s.is_empty() && s.len() <= 8 && s.chars().all(|c| c.is_ascii_alphanumeric()) {
        Some(s)
    } else {
        None
    }
}

/// Turns an arbitrary display name (including Unicode) into a clean ASCII directory slug.
#[must_use]
pub fn slugify_name(name: &str) -> String {
    let mut out = String::new();
    let mut last_dash = false;
    for c in name.trim().chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c.to_ascii_lowercase());
            last_dash = false;
        } else if !last_dash && !out.is_empty() {
            out.push('_');
            last_dash = true;
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        format!("avatar_{}", now_unix_secs() % 100_000)
    } else {
        trimmed.chars().take(40).collect()
    }
}

fn truncate_label(s: &str, max_chars: usize) -> String {
    let mut chars = s.chars();
    let head: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{head}…")
    } else {
        head
    }
}

/// Returns current UNIX timestamp in seconds.
#[must_use]
pub fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Returns current UNIX timestamp in milliseconds.
#[must_use]
pub fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

fn default_engine_str() -> String {
    "musetalk".to_owned()
}
fn default_gfpgan_blend() -> f32 {
    0.85
}
fn default_preset_str() -> String {
    "tech-talk".to_owned()
}
fn default_layout_str() -> String {
    "circle".to_owned()
}
fn default_pip_size() -> u32 {
    320
}
fn default_pip_radius() -> u32 {
    36
}
fn default_seed() -> u64 {
    1247
}
