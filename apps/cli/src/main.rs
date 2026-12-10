//! `lipsync` CLI binary for Apple Silicon local lip-sync engines (`clade:RFC-87`).

#![forbid(unsafe_code)]

use std::{
    io::{self, Write},
    num::NonZeroU32,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use lipsync_rs_core::{
    EngineKind, EnhanceMode, GuidanceSchedule, MaskMode, OutputSpec, PipLayout,
    ReferenceFramePolicy, RenderConfig, SamplerKind, VideoCodec,
};
use lipsync_rs_engine::{LipSyncEngine, ModelPaths, PrepareAvatarOptions};
use lipsync_rs_loader::{inspect_safetensors_header, repo_spec_for, resolve_repo_files};
use lipsync_rs_runtime::{NaxPolicy, RuntimeSession};
use lipsync_rs_vae::AutoencoderKl;
use lipsync_rs_video::prepare_avatar;
use tracing_subscriber::EnvFilter;

#[derive(Debug, Parser)]
#[command(
    name = "lipsync",
    version,
    about = "Apple Silicon local lip-sync digital human engine (MuseTalk 1.5 + LatentSync 1.6)"
)]
struct Cli {
    /// Emit machine-readable JSON output.
    #[arg(long, global = true)]
    json: bool,

    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliEngine {
    /// MuseTalk 1.5 V2 (256px realtime PiP, MIT weights).
    Musetalk,
    /// LatentSync 1.6 (512px high-definition lips, OpenRAIL++ weights).
    Latentsync,
}

impl From<CliEngine> for EngineKind {
    fn from(value: CliEngine) -> Self {
        match value {
            CliEngine::Musetalk => Self::MuseTalkV15,
            CliEngine::Latentsync => Self::LatentSyncV16,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliCodec {
    /// H.264 hardware VideoToolbox (`.mp4`, opaque).
    H264,
    /// HEVC hardware VideoToolbox (`.mp4`, opaque).
    Hevc,
    /// HEVC with Alpha hardware VideoToolbox (`.mov`, transparent PiP).
    HevcAlpha,
    /// Apple ProRes 4444 with Alpha (`.mov`, editing master).
    Prores4444,
}

impl From<CliCodec> for VideoCodec {
    fn from(value: CliCodec) -> Self {
        match value {
            CliCodec::H264 => Self::H264,
            CliCodec::Hevc => Self::Hevc,
            CliCodec::HevcAlpha => Self::HevcAlpha,
            CliCodec::Prores4444 => Self::ProRes4444,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliSampler {
    /// Deterministic DDIM (`eta = 0`).
    Ddim,
    /// 2nd-order multistep DPM-Solver++.
    Dpmpp,
}

impl From<CliSampler> for SamplerKind {
    fn from(value: CliSampler) -> Self {
        match value {
            CliSampler::Ddim => Self::Ddim,
            CliSampler::Dpmpp => Self::DpmSolverPp,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliRefPolicy {
    /// Neutral closed-mouth snapshot frame (prevents same-frame mouth leakage).
    Neutral,
    /// Same-timestamp source video frame (upstream LatentSync default).
    SameFrame,
}

impl From<CliRefPolicy> for ReferenceFramePolicy {
    fn from(value: CliRefPolicy) -> Self {
        match value {
            CliRefPolicy::Neutral => Self::NeutralSnapshotFrame,
            CliRefPolicy::SameFrame => Self::SameTimestampFrame,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliPreset {
    /// Standard engine default.
    Default,
    /// Calm technical-narration preset: compact mouth mask (preserves HD chin), damped lips
    /// (`0.72`), 3-frame temporal smoothing (`0.18`), PiP head stabilization (`0.80`), crisp CAS.
    TechTalk,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliMaskMode {
    /// Full lower-face jawline polygon (cheeks + mouth + chin).
    Full,
    /// Tight mouth-and-upper-chin mask preserving original HD chin contour and cheeks.
    Compact,
}

impl From<CliMaskMode> for MaskMode {
    fn from(value: CliMaskMode) -> Self {
        match value {
            CliMaskMode::Full => Self::FullJaw,
            CliMaskMode::Compact => Self::CompactMouth,
        }
    }
}

#[derive(Debug, Subcommand)]
#[allow(clippy::large_enum_variant)]
enum Command {
    /// Verify Apple Silicon GPU, M5 NAX metallib availability, and unified memory limits.
    Doctor {
        /// Fail with non-zero exit if an M5+ host lacks NAX kernels in mlx.metallib.
        #[arg(long)]
        require_nax: bool,
        /// Optional MLX wired GPU memory limit in GiB.
        #[arg(long)]
        wired_limit_gib: Option<usize>,
    },
    /// Inspect a `.safetensors` checkpoint header without loading tensor payloads into RAM.
    InspectWeights {
        /// Path to a `.safetensors` file.
        path: PathBuf,
    },
    /// Display Hugging Face repository manifest, pruned training files, and license notice.
    ModelInfo {
        /// Target engine (`musetalk` or `latentsync`).
        #[arg(value_enum)]
        engine: CliEngine,
    },
    /// Download pruned inference weights from Hugging Face into the local HF cache.
    Download {
        /// Target engine (`musetalk` or `latentsync`).
        #[arg(value_enum)]
        engine: CliEngine,
    },
    /// Offline Core ML face tracking & streaming VAE pre-encoding into a portable `.avatar` dir.
    Prepare {
        /// Input talking-head source video (`.mp4` or `.mov`).
        video: PathBuf,
        /// Output `.avatar` snapshot directory.
        #[arg(long)]
        out: PathBuf,
        /// Human-readable avatar identifier (defaults to video file stem).
        #[arg(long)]
        name: Option<String>,
        /// Unified models directory containing `musetalk-1.5-fp16/vae.safetensors`.
        #[arg(long)]
        models_dir: Option<PathBuf>,
        /// Direct path to `vae.safetensors` or `vae_mlx.safetensors`.
        #[arg(long)]
        vae: Option<PathBuf>,
        /// Pre-encode only 256x256 MuseTalk latents.
        #[arg(long, conflicts_with = "only_512")]
        only_256: bool,
        /// Pre-encode only 512x512 LatentSync latents.
        #[arg(long, conflicts_with = "only_256")]
        only_512: bool,
        /// Optional cap on source frames to prepare.
        #[arg(long)]
        max_frames: Option<usize>,
        /// Remove blue-violet anti-blue-light screen reflection from eyeglasses.
        #[arg(long)]
        deglare_glasses: bool,
    },
    /// Render a lip-synced video (full-frame or transparent PiP) from an `.avatar` + WAV audio.
    Render {
        /// Prepared `.avatar` directory.
        #[arg(long)]
        avatar: PathBuf,
        /// Narration WAV file (16 kHz / 24 kHz / 48 kHz supported).
        #[arg(long)]
        audio: PathBuf,
        /// Output video file path (`.mp4` or `.mov`).
        #[arg(long)]
        out: PathBuf,
        /// Target lip-sync engine (`musetalk` or `latentsync`).
        #[arg(long, value_enum, default_value_t = CliEngine::Musetalk)]
        engine: CliEngine,
        /// Unified models directory containing `musetalk-1.5-fp16/` and/or `latentsync-1.6/`.
        #[arg(long)]
        models_dir: PathBuf,
        /// Optional override for `vae.safetensors`.
        #[arg(long)]
        vae: Option<PathBuf>,
        /// Optional override for `whisper_encoder.safetensors`.
        #[arg(long)]
        whisper: Option<PathBuf>,
        /// Optional override for MuseTalk `unet.safetensors`.
        #[arg(long)]
        musetalk_unet: Option<PathBuf>,
        /// Optional override for LatentSync `latentsync_unet_mlx.safetensors`.
        #[arg(long)]
        latentsync_unet: Option<PathBuf>,
        /// Optional override for Core ML GFPGAN 512px enhancer (`GFPGAN.mlmodelc` / `.mlpackage`).
        #[arg(long)]
        gfpgan_model: Option<PathBuf>,
        /// High-level style preset (`default` or `tech-talk`).
        #[arg(long, value_enum, default_value_t = CliPreset::Default)]
        preset: CliPreset,
        /// Lower-face blend mask (`full` or `compact` mouth-focused preserving HD chin).
        #[arg(long, value_enum)]
        mask_mode: Option<CliMaskMode>,
        /// Lip-motion amplitude scaling (`0.0..=1.0`; e.g., `0.72` for calm narration).
        #[arg(long)]
        lip_intensity: Option<f32>,
        /// 3-frame temporal smoothing on audio conditioning (`0.0..=0.45`; e.g., `0.18`).
        #[arg(long)]
        temporal_smooth: Option<f32>,
        /// PiP damped head stabilization (`0.0..=1.0`; e.g., `0.80` removes 80% head tilt/sway).
        #[arg(long)]
        stabilize: Option<f32>,
        /// Enable native MLX BF16 (or Core ML fallback) GFPGAN 512px face restoration on MuseTalk
        /// output.
        #[arg(long)]
        gfpgan: bool,
        /// GFPGAN blend weight (`0.0..=1.0`, default `0.85`).
        #[arg(long, default_value_t = 0.85)]
        gfpgan_blend: f32,
        /// PiP framing: `full`, `circle:<diameter>`, or `rounded:<W>x<H>:<radius>`.
        #[arg(long, default_value = "full")]
        pip: String,
        /// Hardware VideoToolbox output codec.
        #[arg(long, value_enum)]
        codec: Option<CliCodec>,
        /// Denoising steps for LatentSync (`4..=50`, default `10`).
        #[arg(long)]
        steps: Option<u32>,
        /// Fixed CFG scale for LatentSync (`1.0..=4.0`, default `1.0`).
        #[arg(long)]
        cfg: Option<f32>,
        /// Dynamic CFG schedule `EARLY:LATE:EARLY_STEPS` (e.g. `2.5:1.0:7`).
        #[arg(long)]
        dynamic_cfg: Option<String>,
        /// Sampler for LatentSync (`ddim` or `dpmpp`).
        #[arg(long, value_enum)]
        sampler: Option<CliSampler>,
        /// Reference frame policy for LatentSync (`neutral` or `same-frame`).
        #[arg(long, value_enum)]
        ref_policy: Option<CliRefPolicy>,
        /// DeepCache feature reuse interval for LatentSync (`0` or `1` disables; default `3`).
        #[arg(long)]
        deepcache_interval: Option<u32>,
        /// Luma CAS sharpening strength (`0.0..=1.0`; `0.7` default for MuseTalk, `0.0` for
        /// LatentSync).
        #[arg(long)]
        cas: Option<f32>,
        /// Deterministic RNG seed for diffusion noise.
        #[arg(long, default_value_t = 1247)]
        seed: u64,
        /// Require M5 NAX kernels in `mlx.metallib`.
        #[arg(long)]
        require_nax: bool,
    },
}

fn parse_pip_layout(spec: &str) -> Result<PipLayout> {
    let s = spec.trim().to_ascii_lowercase();
    if s == "full" || s == "fullframe" {
        return Ok(PipLayout::FullFrame);
    }
    if let Some(rest) = s.strip_prefix("circle:") {
        let d: u32 = rest
            .parse()
            .with_context(|| format!("invalid circle diameter `{rest}`"))?;
        let nz = NonZeroU32::new(d).context("circle diameter must be > 0")?;
        return Ok(PipLayout::Circle { diameter: nz });
    }
    if let Some(rest) = s.strip_prefix("rounded:") {
        let mut parts = rest.split(':');
        let wh = parts
            .next()
            .context("expected `rounded:<W>x<H>:<radius>`")?;
        let radius: u32 = parts
            .next()
            .context("expected radius in `rounded:<W>x<H>:<radius>`")?
            .parse()
            .context("invalid corner radius")?;
        let (w_str, h_str) = wh
            .split_once('x')
            .context("expected `<W>x<H>` in rounded PiP spec")?;
        let w = NonZeroU32::new(w_str.parse::<u32>()?).context("width must be > 0")?;
        let h = NonZeroU32::new(h_str.parse::<u32>()?).context("height must be > 0")?;
        return Ok(PipLayout::RoundedRect {
            width: w,
            height: h,
            radius,
        });
    }
    bail!("unsupported --pip spec `{spec}`; use `full`, `circle:320`, or `rounded:320x320:28`")
}

fn parse_dynamic_cfg(spec: &str) -> Result<GuidanceSchedule> {
    let parts: Vec<&str> = spec.split(':').collect();
    if parts.len() != 3 {
        bail!("expected --dynamic-cfg EARLY:LATE:EARLY_STEPS (e.g. `1.5:1.0:4`), got `{spec}`");
    }
    let early_scale: f32 = parts[0].parse().context("invalid early CFG scale")?;
    let late_scale: f32 = parts[1].parse().context("invalid late CFG scale")?;
    let early_steps: u32 = parts[2].parse().context("invalid early_steps")?;
    Ok(GuidanceSchedule::Dynamic {
        early_scale,
        late_scale,
        early_steps,
    })
}

fn resolve_vae_path(models_dir: Option<&Path>, vae: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = vae {
        return Ok(p.to_path_buf());
    }
    if let Some(dir) = models_dir {
        return Ok(ModelPaths::discover(dir).vae_safetensors);
    }
    bail!("specify either --vae <path> or --models-dir <dir>")
}

fn main() -> Result<()> {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    tracing_subscriber::fmt().with_env_filter(filter).init();

    let cli = Cli::parse();
    let mut out = io::stdout().lock();

    match cli.command {
        Command::Doctor {
            require_nax,
            wired_limit_gib,
        } => {
            let policy = if require_nax {
                NaxPolicy::Require
            } else {
                NaxPolicy::Warn
            };
            let session = RuntimeSession::initialize(policy, wired_limit_gib, None)
                .context("failed to initialize Apple Silicon MLX runtime")?;
            let report = session.report();
            if cli.json {
                writeln!(out, "{}", serde_json::to_string_pretty(report)?)?;
            } else {
                let mem_gib = report.hardware.unified_memory_bytes / (1024 * 1024 * 1024);
                writeln!(out, "lipsync-rs doctor (clade:RFC-87)")?;
                writeln!(out, "  Chip            : {}", report.hardware.chip_brand)?;
                writeln!(out, "  Unified Memory  : {mem_gib} GiB")?;
                writeln!(out, "  GPU Generation  : {:?}", report.hardware.gpu_gen)?;
                writeln!(out, "  MLX NAX Runtime : {}", report.mlx_nax_available)?;
                writeln!(out, "  Metallib Audit  : {:?}", report.nax.status)?;
                if let Some(p) = &report.nax.metallib_path {
                    let mb = report.nax.metallib_bytes.unwrap_or(0) / (1024 * 1024);
                    writeln!(out, "  Metallib Path   : {} ({mb} MiB)", p.display())?;
                }
                writeln!(
                    out,
                    "  MLX Memory Limit: {} MiB",
                    report.memory.memory_limit_bytes / (1024 * 1024)
                )?;
            }
        }
        Command::InspectWeights { path } => {
            let summary = inspect_safetensors_header(&path)
                .with_context(|| format!("failed to inspect {}", path.display()))?;
            if cli.json {
                writeln!(out, "{}", serde_json::to_string_pretty(&summary)?)?;
            } else {
                let mib = summary.total_bytes as f64 / (1024.0 * 1024.0);
                let m_params = summary.total_params as f64 / 1e6;
                writeln!(out, "Safetensors Audit: {}", summary.path.display())?;
                writeln!(out, "  Tensors              : {}", summary.tensor_count)?;
                writeln!(out, "  Parameters           : {m_params:.2}M")?;
                writeln!(out, "  Payload Size         : {mib:.1} MiB")?;
                writeln!(out, "  Dtypes               : {:?}", summary.dtype_counts)?;
                writeln!(
                    out,
                    "  FP32 Tensors         : {}",
                    summary.fp32_tensor_count
                )?;
                writeln!(
                    out,
                    "  L0 D=40->64 Eligible : {}",
                    summary.l0_prealign_candidates
                )?;
            }
        }
        Command::ModelInfo { engine } => {
            let spec = repo_spec_for(engine.into());
            if cli.json {
                writeln!(out, "{}", serde_json::to_string_pretty(&spec)?)?;
            } else {
                writeln!(out, "Engine  : {}", spec.engine.as_str())?;
                writeln!(out, "Repo    : {}", spec.repo_id)?;
                writeln!(out, "License : {}", spec.license.spdx_id())?;
                writeln!(out, "Notice  : {}", spec.license_notice)?;
                writeln!(out, "Required inference files:")?;
                for f in spec.required_files {
                    writeln!(out, "  - {f}")?;
                }
                if !spec.skipped_training_artifacts.is_empty() {
                    writeln!(out, "Skipped training/eval artifacts:")?;
                    for f in spec.skipped_training_artifacts {
                        writeln!(out, "  - {f}")?;
                    }
                }
            }
        }
        Command::Download { engine } => {
            let files = resolve_repo_files(engine.into())
                .context("failed to download pruned model weights from Hugging Face")?;
            if cli.json {
                writeln!(out, "{}", serde_json::to_string_pretty(&files)?)?;
            } else {
                writeln!(out, "Downloaded {} files:", files.len())?;
                for (name, path) in files {
                    writeln!(out, "  {name} -> {}", path.display())?;
                }
            }
        }
        Command::Prepare {
            video,
            out: avatar_dir,
            name,
            models_dir,
            vae,
            only_256,
            only_512,
            max_frames,
            deglare_glasses,
        } => {
            let vae_path = resolve_vae_path(models_dir.as_deref(), vae.as_deref())?;
            let avatar_name = name.unwrap_or_else(|| {
                video
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("avatar")
                    .to_owned()
            });
            let _session = RuntimeSession::initialize(NaxPolicy::Warn, None, None)?;
            let vae_model = AutoencoderKl::from_safetensors(&vae_path)
                .with_context(|| format!("failed to load VAE from {}", vae_path.display()))?;

            let mut opts = PrepareAvatarOptions::dual_engine(avatar_name);
            opts.encode_256 = !only_512;
            opts.encode_512 = !only_256;
            opts.max_frames = max_frames;
            opts.deglare_glasses = deglare_glasses;

            let manifest = prepare_avatar(&video, &avatar_dir, &vae_model, &opts)
                .with_context(|| format!("failed to prepare avatar from {}", video.display()))?;
            if cli.json {
                writeln!(out, "{}", serde_json::to_string_pretty(&manifest)?)?;
            } else {
                writeln!(out, "Prepared avatar snapshot: {}", avatar_dir.display())?;
                writeln!(out, "  Name          : {}", manifest.name)?;
                writeln!(
                    out,
                    "  Resolution    : {}x{} @ {} fps ({} frames)",
                    manifest.width, manifest.height, manifest.fps, manifest.frame_count
                )?;
                writeln!(out, "  Neutral Frame : #{}", manifest.neutral_frame_idx)?;
                writeln!(
                    out,
                    "  Caches        : 256={}, 512={}",
                    manifest.has_latents_256, manifest.has_latents_512
                )?;
            }
        }
        Command::Render {
            avatar,
            audio,
            out: output_video,
            engine: cli_engine,
            models_dir,
            vae,
            whisper,
            musetalk_unet,
            latentsync_unet,
            gfpgan_model,
            preset,
            mask_mode,
            lip_intensity,
            temporal_smooth,
            stabilize,
            gfpgan,
            gfpgan_blend,
            pip,
            codec,
            steps,
            cfg,
            dynamic_cfg,
            sampler,
            ref_policy,
            deepcache_interval,
            cas,
            seed,
            require_nax,
        } => {
            let mut paths = ModelPaths::discover(&models_dir);
            if let Some(p) = vae {
                paths.vae_safetensors = p;
            }
            if let Some(p) = whisper {
                paths.whisper_safetensors = p;
            }
            if let Some(p) = musetalk_unet {
                paths.musetalk_unet = Some(p);
            }
            if let Some(p) = latentsync_unet {
                paths.latentsync_unet = Some(p);
            }
            if let Some(p) = gfpgan_model {
                if p.extension().is_some_and(|e| e == "safetensors") {
                    paths.gfpgan_mlx = Some(p);
                } else {
                    paths.gfpgan_coreml = Some(p);
                }
            }

            let layout = parse_pip_layout(&pip)?;
            let resolved_codec = match codec {
                Some(c) => c.into(),
                None if !matches!(layout, PipLayout::FullFrame) => VideoCodec::HevcAlpha,
                None => VideoCodec::H264,
            };
            let output_spec = OutputSpec::new(layout, resolved_codec);

            let engine_kind: EngineKind = cli_engine.into();
            let mut render_cfg = match (engine_kind, preset) {
                (EngineKind::MuseTalkV15, CliPreset::TechTalk) => {
                    RenderConfig::musetalk_tech_talk()
                }
                (EngineKind::MuseTalkV15, CliPreset::Default) => RenderConfig::musetalk_default(),
                (EngineKind::LatentSyncV16, CliPreset::TechTalk) => {
                    // LatentSync 1.6 already produces natural restrained lip motion at full audio
                    // conditioning with Dynamic CFG; keep fixed desk-camera PiP (stabilize = 0.0).
                    RenderConfig::latentsync_default()
                }
                (EngineKind::LatentSyncV16, CliPreset::Default) => {
                    RenderConfig::latentsync_default()
                }
            };
            render_cfg.seed = seed;
            if let Some(mm) = mask_mode {
                render_cfg.mask_mode = mm.into();
            }
            if let Some(li) = lip_intensity {
                render_cfg.lip_intensity = li;
            }
            if let Some(ts) = temporal_smooth {
                render_cfg.temporal_smooth = ts;
            }
            if let Some(st) = stabilize {
                render_cfg.stabilize = st;
            }
            if let Some(s) = steps {
                render_cfg.steps = s;
            }
            if let Some(dc) = dynamic_cfg {
                render_cfg.guidance = parse_dynamic_cfg(&dc)?;
            } else if let Some(c) = cfg {
                render_cfg.guidance = GuidanceSchedule::Fixed { scale: c };
            }
            if let Some(sm) = sampler {
                render_cfg.sampler = sm.into();
            }
            if let Some(rp) = ref_policy {
                render_cfg.reference_policy = rp.into();
            }
            if let Some(dc_int) = deepcache_interval {
                render_cfg.deepcache_interval = dc_int;
            }
            if gfpgan {
                render_cfg.enhance = EnhanceMode::GfpganCoreMl {
                    blend: gfpgan_blend,
                    cas_strength: cas.unwrap_or(0.25),
                };
            } else if let Some(strength) = cas {
                render_cfg.enhance = if strength > 0.0 {
                    EnhanceMode::LumaCas { strength }
                } else {
                    EnhanceMode::None
                };
            }

            let policy = if require_nax {
                NaxPolicy::Require
            } else {
                NaxPolicy::Warn
            };
            let mut engine = LipSyncEngine::new(paths, policy)?;
            let stats = engine.render(&avatar, &audio, &output_video, &render_cfg, &output_spec)?;

            if cli.json {
                writeln!(out, "{}", serde_json::to_string_pretty(&stats)?)?;
            } else {
                let peak_gib = (stats.peak_memory_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
                writeln!(out, "Rendered: {}", stats.output_path.display())?;
                writeln!(out, "  Engine     : {}", stats.engine.as_str())?;
                writeln!(
                    out,
                    "  Output     : {}x{} ({} frames, {:.2}s)",
                    stats.output_width,
                    stats.output_height,
                    stats.frames_rendered,
                    stats.duration_secs
                )?;
                writeln!(
                    out,
                    "  Throughput : {:.2} fps ({:.2}s wall)",
                    stats.fps,
                    (stats.wall_ms as f64) / 1000.0
                )?;
                writeln!(out, "  Peak GPU   : {peak_gib:.2} GiB")?;
            }
        }
    }

    Ok(())
}
