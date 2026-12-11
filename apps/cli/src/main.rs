//! Unified `lipsync` CLI for Apple Silicon local lip-sync avatars & embedded Lipsync Studio.
//!
//! Running `lipsync` with no subcommand starts the embedded bilingual Lipsync Studio WebUI on
//! `http://127.0.0.1:8787`, auto-downloads MuseTalk 1.5 FP16 + MLX GFPGAN v1.4 weights into
//! `~/.lipsync-rs/models` on first run, auto-discovers a local `voxcpm` daemon, and opens your
//! browser automatically. LatentSync 1.6 MLX weights download on demand from Studio or via
//! `lipsync download latentsync`.

#![forbid(unsafe_code)]

mod daemon;

use std::{
    io::{self, Write},
    net::SocketAddr,
    num::NonZeroU32,
    path::{Path, PathBuf},
    time::Duration,
};

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use lipsync_rs_core::{
    AvatarManifest, EngineKind, EnhanceMode, GuidanceSchedule, MaskMode, OutputSpec, PipLayout,
    ReferenceFramePolicy, RenderConfig, SamplerKind, VideoCodec,
};
use lipsync_rs_engine::{LipSyncEngine, ModelPaths, PrepareAvatarOptions};
use lipsync_rs_loader::{
    ModelAsset, asset_spec_for, inspect_safetensors_header, install_asset_into,
};
use lipsync_rs_runtime::{NaxPolicy, RuntimeSession};
use lipsync_rs_studio::{
    DEFAULT_STUDIO_BIND, StudioServerConfig, default_data_dir, run_studio,
    voxcpm::{VoxCpmTtsInput, discover_voxcpm_url, synthesize_wav},
};
use lipsync_rs_vae::AutoencoderKl;
use lipsync_rs_video::prepare_avatar;
use tracing::{info, warn};
use tracing_subscriber::EnvFilter;

use crate::daemon::{DaemonAction, run_daemon_action};

#[derive(Debug, Parser)]
#[command(
    name = "lipsync",
    version,
    about = "Apple Silicon local lip-sync digital human CLI & embedded Studio (run `lipsync` to \
             launch Studio)"
)]
struct Cli {
    /// Emit machine-readable JSON output where supported.
    #[arg(long, global = true)]
    json: bool,
    /// Local data root for avatars, models, and clips (defaults to `~/.lipsync-rs`).
    #[arg(long, global = true, env = "LIPSYNC_DATA_DIR")]
    data_dir: Option<PathBuf>,
    /// Increase log verbosity (`-v` for info, `-vv` for debug; `RUST_LOG` overrides).
    #[arg(short = 'v', long = "verbose", action = clap::ArgAction::Count, global = true)]
    verbose: u8,
    /// Subcommand to execute (defaults to `studio` when omitted).
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliEngine {
    /// MuseTalk 1.5 V2 (256px realtime PiP, MIT weights).
    Musetalk,
    /// LatentSync 1.6 (512px high-definition lips, OpenRAIL++ weights).
    Latentsync,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliDownloadTarget {
    /// Default startup bundle: MuseTalk 1.5 FP16 + MLX GFPGAN v1.4 (~2.0 GB).
    Default,
    /// MuseTalk 1.5 FP16 + shared VAE & Whisper encoders (~1.88 GB, MIT).
    Musetalk,
    /// Native MLX BF16 GFPGAN v1.4 512px face enhancer (~170 MB, Apache-2.0).
    Gfpgan,
    /// Native MLX FP16 LatentSync 1.6 3D U-Net (~2.54 GB, OpenRAIL++).
    Latentsync,
    /// Download all three models (MuseTalk 1.5 + MLX GFPGAN + LatentSync 1.6).
    All,
}

impl CliDownloadTarget {
    const fn assets(self) -> &'static [ModelAsset] {
        match self {
            Self::Default => ModelAsset::DEFAULT_STARTUP_ASSETS,
            Self::Musetalk => &[ModelAsset::MuseTalkV15],
            Self::Gfpgan => &[ModelAsset::GfpganV14Mlx],
            Self::Latentsync => &[ModelAsset::LatentSyncV16Mlx],
            Self::All => ModelAsset::ALL,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliModelInfoTarget {
    /// MuseTalk 1.5 FP16 (`mlx-community/MuseTalk-1.5-fp16`).
    Musetalk,
    /// Native MLX BF16 GFPGAN v1.4 (`mlpupil/gfpgan-v1.4-mlx`).
    Gfpgan,
    /// Native MLX FP16 LatentSync 1.6 (`mlpupil/latentsync-1.6-mlx`).
    Latentsync,
}

impl From<CliModelInfoTarget> for ModelAsset {
    fn from(value: CliModelInfoTarget) -> Self {
        match value {
            CliModelInfoTarget::Musetalk => Self::MuseTalkV15,
            CliModelInfoTarget::Gfpgan => Self::GfpganV14Mlx,
            CliModelInfoTarget::Latentsync => Self::LatentSyncV16Mlx,
        }
    }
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
enum CliPreset {
    /// Calm technical-narration preset: compact mouth mask (preserves HD chin), damped lips
    /// (`0.72`), 3-frame temporal smoothing (`0.18`), fixed desk-camera PiP, crisp CAS.
    TechTalk,
    /// Standard full-range engine default.
    Default,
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
    /// Launch the embedded bilingual Lipsync Studio WebUI & HTTP API (default when no subcommand is
    /// given).
    #[command(visible_alias = "serve")]
    Studio {
        /// Bind address for the Studio WebUI & HTTP API.
        #[arg(long, default_value = DEFAULT_STUDIO_BIND)]
        bind: SocketAddr,
        /// Models directory (defaults to `~/.lipsync-rs/models`; auto-downloads MuseTalk +
        /// MLX GFPGAN on first run).
        #[arg(long, env = "LIPSYNC_MODELS_DIR")]
        models_dir: Option<PathBuf>,
        /// Local `voxcpm-rs` daemon URL (auto-discovers `~/.voxcpm/daemon.json`).
        #[arg(long, env = "VOXCPM_URL")]
        voxcpm_url: Option<String>,
        /// Seconds of inactivity before unloading U-Net weights from unified GPU memory.
        #[arg(long, default_value_t = 1800)]
        idle_timeout_secs: u64,
        /// Do not automatically open the browser on startup.
        #[arg(long)]
        no_open: bool,
        /// Disable automatic first-run download of MuseTalk 1.5 + MLX GFPGAN weights.
        #[arg(long)]
        no_auto_download: bool,
        /// Fail startup if an M5+ host lacks NAX kernels in `mlx.metallib`.
        #[arg(long)]
        require_nax: bool,
    },
    /// Manage the background Lipsync Studio & API daemon (`start`, `stop`, `status`, `logs`).
    Daemon {
        /// Daemon lifecycle action.
        #[command(subcommand)]
        action: DaemonAction,
    },
    /// List prepared `.avatar` snapshots stored in your local Studio library.
    Avatars,
    /// Verify Apple Silicon GPU, M5 NAX metallib availability, and unified memory limits.
    Doctor {
        /// Fail with non-zero exit if an M5+ host lacks NAX kernels in `mlx.metallib`.
        #[arg(long)]
        require_nax: bool,
        /// Optional MLX wired GPU memory limit in GiB.
        #[arg(long)]
        wired_limit_gib: Option<usize>,
    },
    /// Download inference weights from Hugging Face into `~/.lipsync-rs/models`.
    Download {
        /// Target model bundle (`default`, `musetalk`, `gfpgan`, `latentsync`, or `all`).
        #[arg(value_enum, default_value_t = CliDownloadTarget::Default)]
        target: CliDownloadTarget,
        /// Destination models directory (defaults to `~/.lipsync-rs/models`).
        #[arg(long, env = "LIPSYNC_MODELS_DIR")]
        models_dir: Option<PathBuf>,
    },
    /// Prepare a reusable `.avatar` snapshot from a 10-15s talking-head video (Core ML + VAE).
    Prepare {
        /// Input talking-head source video (`.mp4` or `.mov`).
        video: PathBuf,
        /// Output `.avatar` directory (defaults to `~/.lipsync-rs/avatars/<video-stem>`).
        #[arg(long)]
        out: Option<PathBuf>,
        /// Human-readable avatar identifier (defaults to video file stem).
        #[arg(long)]
        name: Option<String>,
        /// Models directory (defaults to `~/.lipsync-rs/models`).
        #[arg(long, env = "LIPSYNC_MODELS_DIR")]
        models_dir: Option<PathBuf>,
        /// Direct override path to `vae.safetensors`.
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
        /// Disable automatic blue-light eyeglasses glare removal (enabled by default).
        #[arg(long)]
        no_deglare_glasses: bool,
    },
    /// Render a lip-synced video from an `.avatar` + WAV audio (or live `--text` via local VoxCPM).
    Render {
        /// Prepared `.avatar` directory path OR short avatar name inside `~/.lipsync-rs/avatars/`.
        #[arg(long)]
        avatar: PathBuf,
        /// Narration WAV file (16/24/48 kHz). Optional when `--text` is provided.
        #[arg(long)]
        audio: Option<PathBuf>,
        /// Synthesize narration text directly via local `voxcpm-rs` before rendering.
        #[arg(long)]
        text: Option<String>,
        /// Cloned voice name on local `voxcpm-rs` (used with `--text`).
        #[arg(long)]
        voice: Option<String>,
        /// Speaking rate for local `voxcpm-rs` (`0.5..=2.0`, default `1.0`).
        #[arg(long)]
        speed: Option<f32>,
        /// Optional override for local `voxcpm-rs` base URL.
        #[arg(long, env = "VOXCPM_URL")]
        voxcpm_url: Option<String>,
        /// Output video path (defaults to `./<avatar>_lipsync.<ext>`).
        #[arg(long)]
        out: Option<PathBuf>,
        /// Target lip-sync engine (`musetalk` or `latentsync`).
        #[arg(long, value_enum, default_value_t = CliEngine::Musetalk)]
        engine: CliEngine,
        /// Models directory (defaults to `~/.lipsync-rs/models`).
        #[arg(long, env = "LIPSYNC_MODELS_DIR")]
        models_dir: Option<PathBuf>,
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
        /// Optional override for GFPGAN 512px enhancer (`gfpgan_v1.4_mlx.safetensors` or
        /// `.mlmodelc`).
        #[arg(long)]
        gfpgan_model: Option<PathBuf>,
        /// High-level style preset (`tech-talk` or `default`).
        #[arg(long, value_enum, default_value_t = CliPreset::TechTalk)]
        preset: CliPreset,
        /// Lower-face blend mask (`full` or `compact`).
        #[arg(long, value_enum)]
        mask_mode: Option<CliMaskMode>,
        /// Lip-motion amplitude scaling (`0.0..=1.0`).
        #[arg(long)]
        lip_intensity: Option<f32>,
        /// 3-frame temporal smoothing on audio conditioning (`0.0..=0.45`).
        #[arg(long)]
        temporal_smooth: Option<f32>,
        /// PiP damped head stabilization (`0.0..=1.0`).
        #[arg(long)]
        stabilize: Option<f32>,
        /// Enable native MLX BF16 (or Core ML fallback) GFPGAN 512px face restoration on MuseTalk.
        #[arg(long)]
        gfpgan: bool,
        /// GFPGAN blend weight (`0.0..=1.0`, default `0.85`).
        #[arg(long, default_value_t = 0.85)]
        gfpgan_blend: f32,
        /// PiP framing: `full`, `circle:<diameter>`, or `rounded:<W>x<H>:<radius>`
        /// (defaults to `circle:320` for MuseTalk, `full` for LatentSync).
        #[arg(long)]
        pip: Option<String>,
        /// Hardware VideoToolbox output codec (`hevc-alpha` for PiP, `h264` for full-frame).
        #[arg(long, value_enum)]
        codec: Option<CliCodec>,
        /// Denoising steps for LatentSync (`4..=50`, default `10`).
        #[arg(long)]
        steps: Option<u32>,
        /// Fixed CFG scale for LatentSync (`1.0..=4.0`).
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
        /// Luma CAS sharpening strength (`0.0..=1.0`).
        #[arg(long)]
        cas: Option<f32>,
        /// Deterministic RNG seed for diffusion noise.
        #[arg(long, default_value_t = 1247)]
        seed: u64,
        /// Require M5 NAX kernels in `mlx.metallib`.
        #[arg(long)]
        require_nax: bool,
    },
    /// Inspect a `.safetensors` checkpoint header without loading tensor payloads into RAM.
    InspectWeights {
        /// Path to a `.safetensors` file.
        path: PathBuf,
    },
    /// Display Hugging Face repository manifest, pruned training files, and license notice.
    ModelInfo {
        /// Target model (`musetalk`, `gfpgan`, or `latentsync`).
        #[arg(value_enum, default_value_t = CliModelInfoTarget::Musetalk)]
        model: CliModelInfoTarget,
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
        bail!("expected --dynamic-cfg EARLY:LATE:EARLY_STEPS (e.g. `2.5:1.0:7`), got `{spec}`");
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

async fn asset_is_installed(asset: ModelAsset, models_dir: &Path) -> bool {
    let paths = ModelPaths::discover(models_dir);
    match asset {
        ModelAsset::MuseTalkV15 => {
            let has_vae = tokio::fs::try_exists(&paths.vae_safetensors)
                .await
                .unwrap_or(false);
            let has_whisper = tokio::fs::try_exists(&paths.whisper_safetensors)
                .await
                .unwrap_or(false);
            let has_unet = paths.musetalk_unet.as_ref().is_some_and(|p| p.exists());
            has_vae && has_whisper && has_unet
        }
        ModelAsset::GfpganV14Mlx => {
            paths.gfpgan_mlx.as_ref().is_some_and(|p| p.exists())
                || paths.gfpgan_coreml.as_ref().is_some_and(|p| p.exists())
        }
        ModelAsset::LatentSyncV16Mlx => paths.latentsync_unet.as_ref().is_some_and(|p| p.exists()),
        _ => false,
    }
}

async fn download_asset_async(
    asset: ModelAsset,
    models_dir: &Path,
) -> Result<std::collections::BTreeMap<String, PathBuf>> {
    let dir = models_dir.to_path_buf();
    let spec = asset_spec_for(asset);
    tokio::task::spawn_blocking(move || install_asset_into(asset, &dir, None))
        .await
        .context("download worker panicked")?
        .with_context(|| format!("failed to download `{}` from Hugging Face", spec.repo_id))
}

/// Ensures `asset` is available under `models_dir`, downloading from Hugging Face when missing
/// and `auto_download` is `true`.
async fn ensure_asset_weights(
    asset: ModelAsset,
    models_dir: &Path,
    auto_download: bool,
) -> Result<()> {
    if asset_is_installed(asset, models_dir).await {
        return Ok(());
    }
    if !auto_download {
        bail!(
            "{} weights not found in {}; run `lipsync download {}` or pass `--models-dir <dir>`",
            asset.as_str(),
            models_dir.display(),
            asset.as_str(),
        );
    }
    let spec = asset_spec_for(asset);
    let size_mib = spec.approx_size_bytes / (1024 * 1024);
    info!(
        model = asset.as_str(),
        repo = spec.repo_id,
        size_mib,
        dir = %models_dir.display(),
        "downloading model weights from Hugging Face…"
    );
    download_asset_async(asset, models_dir).await?;
    Ok(())
}

/// Ensures the default startup weights (MuseTalk 1.5 FP16 + MLX GFPGAN v1.4) are present so the
/// recommended Studio pipeline works out of the box on a fresh machine.
async fn ensure_startup_weights(models_dir: &Path, auto_download: bool) -> Result<()> {
    ensure_asset_weights(ModelAsset::MuseTalkV15, models_dir, auto_download).await?;
    if auto_download
        && let Err(err) = ensure_asset_weights(ModelAsset::GfpganV14Mlx, models_dir, true).await
    {
        warn!(
            error = %err,
            "optional MLX GFPGAN startup download failed; continuing with MuseTalk fast mode (retry from Studio or `lipsync download gfpgan`)"
        );
    }
    Ok(())
}

/// Resolves `--avatar <path-or-name>`: uses the direct path if it exists, otherwise checks
/// `<data_dir>/avatars/<name>`.
async fn resolve_avatar_path(raw: &Path, data_dir: &Path) -> Result<PathBuf> {
    if tokio::fs::try_exists(raw).await.unwrap_or(false) {
        return Ok(raw.to_path_buf());
    }
    let in_store = data_dir.join("avatars").join(raw);
    if tokio::fs::try_exists(&in_store).await.unwrap_or(false) {
        return Ok(in_store);
    }
    bail!(
        "avatar `{}` not found (checked direct path and {}); run `lipsync avatars` to list local \
         avatars",
        raw.display(),
        in_store.display()
    )
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let default_directive = match cli.verbose {
        0 => "warn,lipsync=info,lipsync_rs_studio=info",
        1 => "info",
        _ => "debug",
    };
    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(default_directive));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .with_writer(io::stderr)
        .init();

    let data_dir = cli.data_dir.unwrap_or_else(default_data_dir);

    let command = cli.command.unwrap_or(Command::Studio {
        bind: DEFAULT_STUDIO_BIND
            .parse()
            .context("invalid default studio bind")?,
        models_dir: None,
        voxcpm_url: None,
        idle_timeout_secs: 1800,
        no_open: false,
        no_auto_download: false,
        require_nax: false,
    });

    match command {
        Command::Studio {
            bind,
            models_dir,
            voxcpm_url,
            idle_timeout_secs,
            no_open,
            no_auto_download,
            require_nax,
        } => {
            let resolved_models = models_dir.unwrap_or_else(|| data_dir.join("models"));
            ensure_startup_weights(&resolved_models, !no_auto_download).await?;
            let paths = ModelPaths::discover(&resolved_models);
            let nax_policy = if require_nax {
                NaxPolicy::Require
            } else {
                NaxPolicy::Warn
            };
            run_studio(StudioServerConfig {
                paths,
                models_dir: resolved_models,
                data_dir,
                bind,
                voxcpm_url,
                idle_timeout: Duration::from_secs(idle_timeout_secs),
                nax_policy,
                open_browser: !no_open,
            })
            .await?;
        }
        Command::Daemon { action } => {
            run_daemon_action(action, &data_dir, cli.json).await?;
        }
        Command::Avatars => {
            let avatars_dir = data_dir.join("avatars");
            let mut found = Vec::new();
            if let Ok(mut rd) = tokio::fs::read_dir(&avatars_dir).await {
                while let Ok(Some(entry)) = rd.next_entry().await {
                    let manifest_path = entry.path().join("manifest.json");
                    if let Ok(raw) = tokio::fs::read_to_string(&manifest_path).await
                        && let Ok(m) = serde_json::from_str::<AvatarManifest>(&raw)
                    {
                        found.push((entry.file_name().to_string_lossy().into_owned(), m));
                    }
                }
            }
            let mut out = io::stdout().lock();
            if cli.json {
                writeln!(out, "{}", serde_json::to_string_pretty(&found)?)?;
            } else if found.is_empty() {
                writeln!(
                    out,
                    "No avatars in {}. Run `lipsync` to record one in Studio, or `lipsync prepare \
                     <video.mov>`.",
                    avatars_dir.display()
                )?;
            } else {
                writeln!(out, "Local avatars ({}):", avatars_dir.display())?;
                for (id, m) in found {
                    let dur = f64::from(m.frame_count.get()) / f64::from(m.fps.get());
                    writeln!(
                        out,
                        "  {id:<20} {}x{} @ {}fps ({dur:.1}s)  256={}  512={}",
                        m.width, m.height, m.fps, m.has_latents_256, m.has_latents_512
                    )?;
                }
            }
        }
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
            let mut out = io::stdout().lock();
            if cli.json {
                writeln!(out, "{}", serde_json::to_string_pretty(report)?)?;
            } else {
                let mem_gib = report.hardware.unified_memory_bytes / (1024 * 1024 * 1024);
                writeln!(out, "lipsync doctor (v{})", lipsync_rs_core::VERSION)?;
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
                writeln!(out, "  Data Directory  : {}", data_dir.display())?;
            }
        }
        Command::InspectWeights { path } => {
            let summary = inspect_safetensors_header(&path)
                .with_context(|| format!("failed to inspect {}", path.display()))?;
            let mut out = io::stdout().lock();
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
        Command::ModelInfo { model } => {
            let spec = asset_spec_for(model.into());
            let mut out = io::stdout().lock();
            if cli.json {
                writeln!(out, "{}", serde_json::to_string_pretty(&spec)?)?;
            } else {
                let size_mib = spec.approx_size_bytes as f64 / (1024.0 * 1024.0);
                writeln!(out, "Model   : {}", spec.asset.as_str())?;
                writeln!(out, "Repo    : {}", spec.repo_id)?;
                writeln!(out, "Subdir  : {}", spec.local_subdir)?;
                writeln!(out, "Size    : ~{size_mib:.1} MiB")?;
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
        Command::Download { target, models_dir } => {
            let target_models = models_dir.unwrap_or_else(|| data_dir.join("models"));
            let mut all_installed = std::collections::BTreeMap::new();
            for &asset in target.assets() {
                let spec = asset_spec_for(asset);
                info!(
                    model = asset.as_str(),
                    repo = spec.repo_id,
                    "downloading weights from Hugging Face…"
                );
                let files = download_asset_async(asset, &target_models).await?;
                for (name, path) in files {
                    all_installed.insert(format!("{}/{name}", spec.local_subdir), path);
                }
            }
            let mut out = io::stdout().lock();
            if cli.json {
                writeln!(out, "{}", serde_json::to_string_pretty(&all_installed)?)?;
            } else {
                writeln!(
                    out,
                    "Installed {} model files into {}:",
                    all_installed.len(),
                    target_models.display()
                )?;
                for (name, path) in all_installed {
                    writeln!(out, "  {name} -> {}", path.display())?;
                }
            }
        }
        Command::Prepare {
            video,
            out: avatar_dir_opt,
            name,
            models_dir,
            vae,
            only_256,
            only_512,
            max_frames,
            no_deglare_glasses,
        } => {
            let resolved_models = models_dir.unwrap_or_else(|| data_dir.join("models"));
            if vae.is_none() {
                ensure_asset_weights(ModelAsset::MuseTalkV15, &resolved_models, true).await?;
            }
            let vae_path =
                vae.unwrap_or_else(|| ModelPaths::discover(&resolved_models).vae_safetensors);
            let avatar_name = name.unwrap_or_else(|| {
                video
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("avatar")
                    .to_owned()
            });
            let avatar_dir =
                avatar_dir_opt.unwrap_or_else(|| data_dir.join("avatars").join(&avatar_name));

            let _session = RuntimeSession::initialize(NaxPolicy::Warn, None, None)?;
            let vae_model = AutoencoderKl::from_safetensors(&vae_path)
                .with_context(|| format!("failed to load VAE from {}", vae_path.display()))?;

            let mut opts = PrepareAvatarOptions::dual_engine(avatar_name);
            opts.encode_256 = !only_512;
            opts.encode_512 = !only_256;
            opts.max_frames = max_frames;
            opts.deglare_glasses = !no_deglare_glasses;

            let manifest = prepare_avatar(&video, &avatar_dir, &vae_model, &opts)
                .with_context(|| format!("failed to prepare avatar from {}", video.display()))?;
            let mut out = io::stdout().lock();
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
            text,
            voice,
            speed,
            voxcpm_url,
            out: output_video_opt,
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
            let resolved_models = models_dir.unwrap_or_else(|| data_dir.join("models"));
            if vae.is_none() && whisper.is_none() {
                ensure_asset_weights(ModelAsset::MuseTalkV15, &resolved_models, true).await?;
            }
            if gfpgan && gfpgan_model.is_none() {
                ensure_asset_weights(ModelAsset::GfpganV14Mlx, &resolved_models, true).await?;
            }
            if matches!(cli_engine, CliEngine::Latentsync) && latentsync_unet.is_none() {
                ensure_asset_weights(ModelAsset::LatentSyncV16Mlx, &resolved_models, true).await?;
            }
            let avatar_path = resolve_avatar_path(&avatar, &data_dir).await?;

            // Resolve audio: either direct WAV or inline VoxCPM TTS synthesis.
            let (audio_wav, temp_tts_path) = if let Some(wav_path) = audio {
                (wav_path, None)
            } else if let Some(script_text) = text {
                let base_url = discover_voxcpm_url(voxcpm_url.as_deref()).await;
                info!(url = %base_url, "synthesizing narration via local voxcpm-rs…");
                let client = reqwest::Client::new();
                let synth = synthesize_wav(
                    &client,
                    &base_url,
                    &VoxCpmTtsInput {
                        url: Some(base_url.clone()),
                        text: script_text,
                        voice,
                        preset: None,
                        instruct: None,
                        speed,
                        cfg: None,
                        steps: None,
                        seed: None,
                    },
                )
                .await
                .map_err(|e| anyhow::anyhow!(e))?;
                let tmp_dir = data_dir.join("audio");
                tokio::fs::create_dir_all(&tmp_dir).await?;
                let tmp_wav = tmp_dir.join(format!("cli_tts_{}.wav", std::process::id()));
                tokio::fs::write(&tmp_wav, &synth.wav_bytes).await?;
                (tmp_wav.clone(), Some(tmp_wav))
            } else {
                bail!("provide either `--audio <wav>` or `--text \"...\"` (for local VoxCPM TTS)");
            };

            let mut paths = ModelPaths::discover(&resolved_models);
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

            let engine_kind: EngineKind = cli_engine.into();
            let pip_spec = pip.unwrap_or_else(|| match engine_kind {
                EngineKind::MuseTalkV15 => "circle:320".to_owned(),
                EngineKind::LatentSyncV16 => "full".to_owned(),
            });
            let layout = parse_pip_layout(&pip_spec)?;
            let resolved_codec = match codec {
                Some(c) => c.into(),
                None if !matches!(layout, PipLayout::FullFrame) => VideoCodec::HevcAlpha,
                None => VideoCodec::H264,
            };
            let output_spec = OutputSpec::new(layout, resolved_codec);

            let output_video = output_video_opt.unwrap_or_else(|| {
                let stem = avatar_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("avatar");
                PathBuf::from(format!(
                    "{stem}_lipsync.{}",
                    resolved_codec.default_extension()
                ))
            });

            let mut render_cfg = match (engine_kind, preset) {
                (EngineKind::MuseTalkV15, CliPreset::TechTalk) => {
                    RenderConfig::musetalk_tech_talk()
                }
                (EngineKind::MuseTalkV15, CliPreset::Default) => RenderConfig::musetalk_default(),
                (EngineKind::LatentSyncV16, _) => RenderConfig::latentsync_default(),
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
            let stats = engine.render(
                &avatar_path,
                &audio_wav,
                &output_video,
                &render_cfg,
                &output_spec,
            )?;
            if let Some(tmp) = temp_tts_path {
                let _ = tokio::fs::remove_file(tmp).await;
            }

            let mut out = io::stdout().lock();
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
