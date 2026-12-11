//! Detached background daemon lifecycle management for `lipsync daemon {start,stop,status,logs}`.
//!
//! Spawns `lipsync studio --no-open` as a freshly exec'd process (never Unix `fork()`, which is
//! unsafe with Apple Metal / Objective-C runtimes), persists state in
//! `<data_dir>/daemon.json`, and stops strictly by recorded PID.

use std::{
    io::{self, Write},
    net::SocketAddr,
    path::{Path, PathBuf},
    process::Stdio,
    time::Duration,
};

use anyhow::{Context, Result, bail};
use clap::Subcommand;
use lipsync_rs_studio::{DEFAULT_STUDIO_BIND, bind_or_fallback, studio::now_unix_secs};
use serde::{Deserialize, Serialize};
use tokio::process::Command;

/// Subcommands under `lipsync daemon`.
#[derive(Debug, Subcommand)]
pub enum DaemonAction {
    /// Start the background `lipsync` Studio & API daemon and wait until ready.
    Start {
        /// Bind address for the Studio & HTTP API.
        #[arg(long, default_value = DEFAULT_STUDIO_BIND)]
        bind: SocketAddr,
        /// Optional models directory (defaults to `<data_dir>/models`).
        #[arg(long, env = "LIPSYNC_MODELS_DIR")]
        models_dir: Option<PathBuf>,
        /// Optional local `voxcpm-rs` daemon URL.
        #[arg(long, env = "VOXCPM_URL")]
        voxcpm_url: Option<String>,
        /// Seconds of inactivity before unloading U-Nets from unified GPU memory.
        #[arg(long, default_value_t = 1800)]
        idle_timeout_secs: u64,
        /// Open the Studio WebUI in the default browser once ready.
        #[arg(long)]
        open: bool,
    },
    /// Stop the running background `lipsync` daemon cleanly by recorded PID.
    Stop,
    /// Show daemon status, URL, PID, loaded engines, and GPU memory usage.
    Status,
    /// Print recent lines from `<data_dir>/daemon.log`.
    Logs {
        /// Number of trailing lines to show.
        #[arg(long, short = 'n', default_value_t = 60)]
        lines: usize,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct DaemonStateFile {
    pid: u32,
    bind: String,
    url: String,
    models_dir: PathBuf,
    data_dir: PathBuf,
    started_at_unix: u64,
}

fn state_path(data_dir: &Path) -> PathBuf {
    data_dir.join("daemon.json")
}

fn log_path(data_dir: &Path) -> PathBuf {
    data_dir.join("daemon.log")
}

async fn read_state(data_dir: &Path) -> Option<DaemonStateFile> {
    let raw = tokio::fs::read_to_string(state_path(data_dir)).await.ok()?;
    serde_json::from_str(&raw).ok()
}

async fn is_pid_alive(pid: u32) -> bool {
    Command::new("kill")
        .args(["-0", &pid.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .await
        .is_ok_and(|s| s.success())
}

/// Executes a `lipsync daemon` subcommand.
///
/// # Errors
///
/// Returns an error if the daemon cannot be started, reached, or stopped.
pub async fn run_daemon_action(
    action: DaemonAction,
    data_dir: &Path,
    json_out: bool,
) -> Result<()> {
    tokio::fs::create_dir_all(data_dir).await?;
    let mut out = io::stdout().lock();

    match action {
        DaemonAction::Start {
            bind,
            models_dir,
            voxcpm_url,
            idle_timeout_secs,
            open,
        } => {
            if let Some(existing) = read_state(data_dir).await
                && is_pid_alive(existing.pid).await
            {
                if json_out {
                    writeln!(out, "{}", serde_json::to_string_pretty(&existing)?)?;
                } else {
                    writeln!(
                        out,
                        "lipsync daemon is already running (pid {}, {})",
                        existing.pid, existing.url
                    )?;
                }
                return Ok(());
            }

            let actual_bind = {
                let (probe, actual) = bind_or_fallback(bind).await?;
                drop(probe);
                actual
            };

            let resolved_models = models_dir.unwrap_or_else(|| data_dir.join("models"));
            let exe = std::env::current_exe().context("failed to locate current lipsync binary")?;
            let log_file_path = log_path(data_dir);
            let log_file = tokio::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&log_file_path)
                .await
                .with_context(|| format!("failed to open {}", log_file_path.display()))?;
            let std_log = log_file.into_std().await;
            let std_err = std_log.try_clone()?;

            let mut cmd = Command::new(&exe);
            cmd.args([
                "studio",
                "--no-open",
                "--bind",
                &actual_bind.to_string(),
                "--data-dir",
                &data_dir.to_string_lossy(),
                "--models-dir",
                &resolved_models.to_string_lossy(),
                "--idle-timeout-secs",
                &idle_timeout_secs.to_string(),
            ]);
            if let Some(ref vurl) = voxcpm_url {
                cmd.args(["--voxcpm-url", vurl]);
            }
            cmd.stdin(Stdio::null())
                .stdout(Stdio::from(std_log))
                .stderr(Stdio::from(std_err));

            let child = cmd.spawn().context("failed to spawn lipsync daemon")?;
            let pid = child.id().context("spawned daemon has no PID")?;
            let url = format!("http://{actual_bind}");

            let state = DaemonStateFile {
                pid,
                bind: actual_bind.to_string(),
                url: url.clone(),
                models_dir: resolved_models,
                data_dir: data_dir.to_path_buf(),
                started_at_unix: now_unix_secs(),
            };
            tokio::fs::write(state_path(data_dir), serde_json::to_string_pretty(&state)?).await?;

            // Wait up to 30s for /v1/health to respond (allows first-run model download/init).
            let client = reqwest::Client::builder()
                .timeout(Duration::from_secs(2))
                .build()?;
            let mut healthy = false;
            for _ in 0..60 {
                if !is_pid_alive(pid).await {
                    let _ = tokio::fs::remove_file(state_path(data_dir)).await;
                    bail!(
                        "lipsync daemon exited early; inspect logs with `lipsync daemon logs` ({})",
                        log_file_path.display()
                    );
                }
                if let Ok(resp) = client.get(format!("{url}/v1/health")).send().await
                    && resp.status().is_success()
                {
                    healthy = true;
                    break;
                }
                tokio::time::sleep(Duration::from_millis(500)).await;
            }

            if open && healthy {
                let _ = Command::new("open").arg(&url).spawn();
            }

            if json_out {
                writeln!(
                    out,
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "pid": pid,
                        "url": url,
                        "healthy": healthy,
                        "logPath": log_file_path,
                    }))?
                )?;
            } else if healthy {
                writeln!(out, "lipsync Studio daemon started (pid {pid})")?;
                writeln!(out, "  Studio UI : {url}/")?;
                writeln!(out, "  API Docs  : {url}/docs")?;
                writeln!(out, "  Logs      : {}", log_file_path.display())?;
            } else {
                writeln!(
                    out,
                    "lipsync daemon spawned (pid {pid}) and is still initializing (possibly \
                     downloading weights); check `lipsync daemon logs`."
                )?;
            }
        }
        DaemonAction::Stop => {
            let Some(st) = read_state(data_dir).await else {
                if json_out {
                    writeln!(out, "{{\"stopped\":false,\"reason\":\"not running\"}}")?;
                } else {
                    writeln!(out, "lipsync daemon is not running.")?;
                }
                return Ok(());
            };
            if is_pid_alive(st.pid).await {
                let _ = Command::new("kill")
                    .args(["-TERM", &st.pid.to_string()])
                    .status()
                    .await;
                for _ in 0..20 {
                    if !is_pid_alive(st.pid).await {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(150)).await;
                }
            }
            let _ = tokio::fs::remove_file(state_path(data_dir)).await;
            if json_out {
                writeln!(out, "{{\"stopped\":true,\"pid\":{}}}", st.pid)?;
            } else {
                writeln!(out, "Stopped lipsync daemon (pid {}).", st.pid)?;
            }
        }
        DaemonAction::Status => {
            let Some(st) = read_state(data_dir).await else {
                if json_out {
                    writeln!(out, "{{\"running\":false}}")?;
                } else {
                    writeln!(out, "lipsync daemon: stopped")?;
                }
                return Ok(());
            };
            let alive = is_pid_alive(st.pid).await;
            let client = reqwest::Client::builder()
                .timeout(Duration::from_secs(2))
                .build()?;
            let health: Option<serde_json::Value> = if alive {
                match client.get(format!("{}/v1/health", st.url)).send().await {
                    Ok(r) if r.status().is_success() => r.json().await.ok(),
                    _ => None,
                }
            } else {
                None
            };
            if json_out {
                writeln!(
                    out,
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "running": alive,
                        "pid": st.pid,
                        "url": st.url,
                        "health": health,
                    }))?
                )?;
            } else if alive {
                writeln!(out, "lipsync daemon: running (pid {})", st.pid)?;
                writeln!(out, "  Studio UI : {}/", st.url)?;
                if let Some(h) = health {
                    let chip = h["chip"].as_str().unwrap_or("Apple Silicon");
                    let active_mb = h["activeMemoryBytes"].as_u64().unwrap_or(0) / (1024 * 1024);
                    let peak_mb = h["peakMemoryBytes"].as_u64().unwrap_or(0) / (1024 * 1024);
                    writeln!(
                        out,
                        "  GPU       : {chip} (active {active_mb} MiB / peak {peak_mb} MiB)"
                    )?;
                }
            } else {
                writeln!(
                    out,
                    "lipsync daemon: stale PID {} (not running; run `lipsync daemon start`)",
                    st.pid
                )?;
            }
        }
        DaemonAction::Logs { lines } => {
            let path = log_path(data_dir);
            if !tokio::fs::try_exists(&path).await.unwrap_or(false) {
                writeln!(out, "No daemon log found at {}", path.display())?;
                return Ok(());
            }
            let content = tokio::fs::read_to_string(&path).await?;
            let all: Vec<&str> = content.lines().collect();
            let start = all.len().saturating_sub(lines);
            for line in &all[start..] {
                writeln!(out, "{line}")?;
            }
        }
    }

    Ok(())
}
