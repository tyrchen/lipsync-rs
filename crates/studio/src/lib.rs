//! Embedded bilingual Lipsync Studio WebUI, HTTP v1 API, webcam avatar library, and local
//! `voxcpm-rs` voice-clone bridge.
//!
//! Used directly by `lipsync studio` / `lipsync serve` (unified CLI) as well as standalone
//! `lipsync-rs-server` or any external Rust app embedding the Axum router.

#![forbid(unsafe_code)]

pub mod actor;
pub mod routes;
pub mod studio;
pub mod voxcpm;

use std::{net::SocketAddr, path::PathBuf, time::Duration};

use anyhow::Context;
use lipsync_rs_core::VERSION;
use lipsync_rs_engine::ModelPaths;
use lipsync_rs_runtime::NaxPolicy;
use tokio::net::TcpListener;
use tracing::{info, warn};

pub use crate::{
    actor::{GpuActorHandle, HealthResponse, PrepareRequest, RenderRequest, UnloadResponse},
    routes::build_router,
    studio::{
        AvatarSummary, ClipMetadata, ModelCapabilities, ModelCatalogItem, ModelDownloadStatus,
        StudioJob, StudioState,
    },
    voxcpm::{DEFAULT_VOXCPM_URL, VoxCpmStatus, discover_voxcpm_url},
};

/// Default bind address for `lipsync studio` / `lipsync serve`.
pub const DEFAULT_STUDIO_BIND: &str = "127.0.0.1:8787";

/// Configuration for starting the embedded Lipsync Studio HTTP server.
#[derive(Debug, Clone)]
pub struct StudioServerConfig {
    /// Resolved local model weight paths.
    pub paths: ModelPaths,
    /// Models directory used for on-demand downloads (`<data_dir>/models` by default).
    pub models_dir: PathBuf,
    /// Local data directory holding `avatars/`, `outputs/`, `audio/`, and `uploads/`.
    pub data_dir: PathBuf,
    /// Socket address to listen on (default `127.0.0.1:8787`).
    pub bind: SocketAddr,
    /// Optional explicit `voxcpm-rs` base URL (auto-discovers `~/.voxcpm/daemon.json` when
    /// `None`).
    pub voxcpm_url: Option<String>,
    /// Idle timeout before resident U-Net weights are unloaded from unified GPU memory.
    pub idle_timeout: Duration,
    /// Policy for enforcing M5+ Metal 4 NAX kernels.
    pub nax_policy: NaxPolicy,
    /// Open `http://<bind>` automatically in the default macOS browser on startup.
    pub open_browser: bool,
}

/// Returns the default local data root (`~/.lipsync-rs`).
#[must_use]
pub fn default_data_dir() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".lipsync-rs")
}

/// Binds `requested`, automatically falling back to an OS-assigned ephemeral free port on the
/// same IP address when `requested` is already in use.
///
/// # Errors
///
/// Returns an error if neither `requested` nor an ephemeral port can be bound.
pub async fn bind_or_fallback(requested: SocketAddr) -> anyhow::Result<(TcpListener, SocketAddr)> {
    match TcpListener::bind(requested).await {
        Ok(listener) => {
            let actual = listener.local_addr().unwrap_or(requested);
            Ok((listener, actual))
        }
        Err(err) if err.kind() == std::io::ErrorKind::AddrInUse => {
            let ephemeral = SocketAddr::new(requested.ip(), 0);
            let listener = TcpListener::bind(ephemeral).await.with_context(|| {
                format!("failed to bind {requested} or an ephemeral fallback port")
            })?;
            let actual = listener.local_addr().unwrap_or(ephemeral);
            warn!(
                requested = %requested,
                actual = %actual,
                "port already in use; automatically switched to free port"
            );
            Ok((listener, actual))
        }
        Err(err) => Err(err).with_context(|| format!("failed to bind {requested}")),
    }
}

/// Starts the dedicated MLX GPU Actor and serves the embedded Lipsync Studio WebUI & HTTP API
/// until `Ctrl+C` (or SIGTERM).
///
/// # Errors
///
/// Returns an error if the GPU Actor fails to initialize, data directories cannot be created,
/// or the TCP listener cannot bind to `cfg.bind` or a fallback port.
pub async fn run_studio(cfg: StudioServerConfig) -> anyhow::Result<()> {
    let default_voxcpm_url = discover_voxcpm_url(cfg.voxcpm_url.as_deref()).await;

    let actor = GpuActorHandle::spawn(cfg.paths.clone(), cfg.nax_policy, cfg.idle_timeout)?;
    let state = StudioState::new(
        actor,
        cfg.data_dir.clone(),
        cfg.models_dir.clone(),
        cfg.paths,
        default_voxcpm_url.clone(),
    )
    .await?;
    let app = build_router(state);

    let (listener, local_addr) = bind_or_fallback(cfg.bind).await?;
    let studio_url = format!("http://{local_addr}");
    info!(
        version = VERSION,
        studio_url = %studio_url,
        data_dir = %cfg.data_dir.display(),
        voxcpm_url = %default_voxcpm_url,
        "lipsync Studio & API listening"
    );

    if cfg.open_browser {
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

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => {},
        () = terminate => {},
    }
    info!("received shutdown signal");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_bind_or_fallback_picks_random_free_port_when_occupied() {
        let occupied = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("should bind test port");
        let busy_addr = occupied.local_addr().expect("should have local_addr");

        let (_fallback_listener, actual) = bind_or_fallback(busy_addr)
            .await
            .expect("fallback bind should succeed");
        assert_eq!(actual.ip(), busy_addr.ip());
        assert_ne!(actual.port(), busy_addr.port());
        assert_ne!(actual.port(), 0);
    }
}
