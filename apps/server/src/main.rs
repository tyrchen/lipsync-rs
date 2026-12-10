//! Entry point for `lipsync-rs-server` — persistent Apple Silicon lip-sync HTTP daemon.

#![forbid(unsafe_code)]

mod actor;
mod routes;
mod telemetry;

use std::{net::SocketAddr, path::PathBuf, time::Duration};

use anyhow::Context;
use clap::Parser;
use lipsync_rs_core::VERSION;
use lipsync_rs_engine::ModelPaths;
use lipsync_rs_runtime::NaxPolicy;
use tokio::net::TcpListener;
use tracing::info;

use crate::{actor::GpuActorHandle, routes::build_router};

#[derive(Debug, Parser)]
#[command(
    name = "lipsync-rs-server",
    version,
    about = "Persistent Apple Silicon lip-sync HTTP daemon (MuseTalk 1.5 + LatentSync 1.6)"
)]
struct Args {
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
    /// Bind address for the local HTTP API.
    #[arg(long, default_value = "127.0.0.1:8787")]
    bind: SocketAddr,
    /// Seconds of inactivity before resident U-Net weights are unloaded from GPU memory.
    #[arg(long, default_value_t = 1800)]
    idle_timeout_secs: u64,
    /// Fail startup if an M5+ GPU lacks NAX kernels in `mlx.metallib`.
    #[arg(long)]
    require_nax: bool,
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
    let app = build_router(actor);

    let listener = TcpListener::bind(args.bind)
        .await
        .with_context(|| format!("failed to bind {}", args.bind))?;
    info!(version = VERSION, addr = %args.bind, "lipsync-rs-server listening");

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .context("HTTP server error")?;
    Ok(())
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
    info!("received shutdown signal");
}
