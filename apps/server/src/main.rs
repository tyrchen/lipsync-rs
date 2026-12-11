//! Thin standalone entry point for `lipsync-rs-server` delegating to [`lipsync_rs_studio`].

#![forbid(unsafe_code)]

mod telemetry;

use std::{net::SocketAddr, path::PathBuf, time::Duration};

use clap::Parser;
use lipsync_rs_engine::ModelPaths;
use lipsync_rs_runtime::NaxPolicy;
use lipsync_rs_studio::{DEFAULT_STUDIO_BIND, StudioServerConfig, default_data_dir, run_studio};

#[derive(Debug, Parser)]
#[command(
    name = "lipsync-rs-server",
    version,
    about = "Standalone Apple Silicon lip-sync HTTP daemon & Studio WebUI"
)]
struct Args {
    /// Unified models directory (defaults to `~/.lipsync-rs/models`).
    #[arg(long, env = "LIPSYNC_MODELS_DIR")]
    models_dir: Option<PathBuf>,
    /// Local Studio data directory (defaults to `~/.lipsync-rs`).
    #[arg(long, env = "LIPSYNC_DATA_DIR")]
    data_dir: Option<PathBuf>,
    /// Optional override for the local `voxcpm-rs` daemon URL.
    #[arg(long, env = "VOXCPM_URL")]
    voxcpm_url: Option<String>,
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
    /// Optional override for Core ML GFPGAN 512px enhancer.
    #[arg(long)]
    gfpgan_model: Option<PathBuf>,
    /// Bind address for the local Studio & HTTP API.
    #[arg(long, default_value = DEFAULT_STUDIO_BIND)]
    bind: SocketAddr,
    /// Seconds of inactivity before resident U-Net weights are unloaded from GPU memory.
    #[arg(long, default_value_t = 1800)]
    idle_timeout_secs: u64,
    /// Fail startup if an M5+ GPU lacks NAX kernels in `mlx.metallib`.
    #[arg(long)]
    require_nax: bool,
    /// Open the Studio WebUI in the default macOS browser automatically on startup.
    #[arg(long)]
    open: bool,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    telemetry::init()?;
    let args = Args::parse();

    let data_dir = args.data_dir.unwrap_or_else(default_data_dir);
    let models_dir = args.models_dir.unwrap_or_else(|| data_dir.join("models"));
    let mut paths = ModelPaths::discover(&models_dir);
    if let Some(p) = args.vae {
        paths.vae_safetensors = p;
    }
    if let Some(p) = args.whisper {
        paths.whisper_safetensors = p;
    }
    if let Some(p) = args.musetalk_unet {
        paths.musetalk_unet = Some(p);
    }
    if let Some(p) = args.latentsync_unet {
        paths.latentsync_unet = Some(p);
    }
    if let Some(p) = args.gfpgan_model {
        paths.gfpgan_coreml = Some(p);
    }

    let nax_policy = if args.require_nax {
        NaxPolicy::Require
    } else {
        NaxPolicy::Warn
    };

    run_studio(StudioServerConfig {
        paths,
        models_dir,
        data_dir,
        bind: args.bind,
        voxcpm_url: args.voxcpm_url,
        idle_timeout: Duration::from_secs(args.idle_timeout_secs),
        nax_policy,
        open_browser: args.open,
    })
    .await
}
