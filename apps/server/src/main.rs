//! Entry point for `lipsync-rs-server` — persistent Apple Silicon lip-sync HTTP daemon &
//! embedded Lipsync Studio WebUI.

#![forbid(unsafe_code)]

mod actor;
mod routes;
mod studio;
mod telemetry;
mod voxcpm;

use std::{net::SocketAddr, path::PathBuf, time::Duration};

use anyhow::Context;
use clap::Parser;
use lipsync_rs_core::VERSION;
use lipsync_rs_engine::ModelPaths;
use lipsync_rs_runtime::NaxPolicy;
use tokio::net::TcpListener;
use tracing::info;

use crate::{
    actor::GpuActorHandle,
    routes::build_router,
    studio::{ModelCapabilities, StudioState},
    voxcpm::discover_voxcpm_url,
};

#[derive(Debug, Parser)]
#[command(
    name = "lipsync-rs-server",
    version,
    about = "Persistent Apple Silicon lip-sync HTTP daemon & Studio WebUI (MuseTalk 1.5 + \
             LatentSync 1.6)"
)]
struct Args {
    /// Unified models directory containing `musetalk-1.5-fp16/`, `latentsync-1.6/`, and optional
    /// `gfpgan-mlx/`.
    #[arg(long, env = "LIPSYNC_MODELS_DIR")]
    models_dir: PathBuf,
    /// Local Studio data directory for avatars, rendered clips, and audio (`~/.lipsync-rs`).
    #[arg(long, env = "LIPSYNC_DATA_DIR")]
    data_dir: Option<PathBuf>,
    /// Optional override for the local `voxcpm-rs` daemon URL (auto-discovers
    /// `~/.voxcpm/daemon.json`).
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
    /// Optional override for Core ML GFPGAN 512px enhancer (`GFPGAN.mlmodelc` / `.mlpackage`).
    #[arg(long)]
    gfpgan_model: Option<PathBuf>,
    /// Bind address for the local Studio & HTTP API.
    #[arg(long, default_value = "127.0.0.1:8787")]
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

    let mut paths = ModelPaths::discover(&args.models_dir);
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

    let capabilities = ModelCapabilities::from_paths(&paths);
    let data_dir = args.data_dir.unwrap_or_else(default_data_dir);
    let default_voxcpm_url = discover_voxcpm_url(args.voxcpm_url.as_deref()).await;

    let nax_policy = if args.require_nax {
        NaxPolicy::Require
    } else {
        NaxPolicy::Warn
    };

    let actor = GpuActorHandle::spawn(
        paths,
        nax_policy,
        Duration::from_secs(args.idle_timeout_secs),
    )?;
    let state = StudioState::new(
        actor,
        data_dir.clone(),
        default_voxcpm_url.clone(),
        capabilities,
    )
    .await?;
    let app = build_router(state);

    let listener = TcpListener::bind(args.bind)
        .await
        .with_context(|| format!("failed to bind {}", args.bind))?;
    let studio_url = format!("http://{}", args.bind);
    info!(
        version = VERSION,
        studio_url = %studio_url,
        data_dir = %data_dir.display(),
        voxcpm_url = %default_voxcpm_url,
        "lipsync-rs Studio & API listening"
    );

    if args.open {
        let _ = tokio::process::Command::new("open")
            .arg(&studio_url)
            .spawn();
    }

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .context("HTTP server error")?;
    Ok(())
}

fn default_data_dir() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".lipsync-rs")
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
    info!("received shutdown signal");
}
