//! Dedicated single-threaded MLX GPU Actor for `lipsync-rs-server`.
//!
//! Because MLX `Array` is `!Send + !Sync`, all Metal GPU inference runs serially on one owned
//! OS thread, keeping VAE/Whisper/U-Net weights hot across requests and automatically unloading
//! U-Nets after the configured idle period.

use std::{
    path::PathBuf,
    sync::mpsc::{self, RecvTimeoutError, SyncSender},
    thread,
    time::{Duration, Instant},
};

use lipsync_rs_core::{AvatarManifest, EngineKind, OutputSpec, RenderConfig};
use lipsync_rs_engine::{LipSyncEngine, ModelPaths, PrepareAvatarOptions, RenderStats};
use lipsync_rs_runtime::{MemorySnapshot, NaxPolicy};
use serde::{Deserialize, Serialize};
use tokio::sync::oneshot;
use tracing::{debug, error, info, warn};

/// Health status reported by `GET /v1/health`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HealthResponse {
    /// Service status (`"ok"`).
    pub status: String,
    /// Apple Silicon chip brand string.
    pub chip: String,
    /// Whether Metal 4 NAX is available at runtime.
    pub mlx_nax_available: bool,
    /// Engines whose U-Net is currently resident in unified memory.
    pub loaded_engines: Vec<EngineKind>,
    /// Current active MLX GPU allocation (bytes).
    pub active_memory_bytes: usize,
    /// Peak MLX GPU allocation (bytes).
    pub peak_memory_bytes: usize,
    /// Daemon uptime in seconds.
    pub uptime_secs: u64,
}

/// Request payload for `POST /v1/prepare`.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PrepareRequest {
    /// Path to the input reference video.
    pub source_video: PathBuf,
    /// Destination `.avatar` directory path.
    pub output_dir: PathBuf,
    /// Human-readable avatar name.
    pub name: String,
    /// Whether to pre-encode 256x256 MuseTalk latents (default `true`).
    #[serde(default = "default_true")]
    pub encode_256: bool,
    /// Whether to pre-encode 512x512 LatentSync latents (default `true`).
    #[serde(default = "default_true")]
    pub encode_512: bool,
    /// Optional cap on source frames to prepare.
    #[serde(default)]
    pub max_frames: Option<usize>,
    /// Remove blue-violet anti-blue-light screen reflection from eyeglasses.
    #[serde(default)]
    pub deglare_glasses: bool,
}

/// Request payload for `POST /v1/render`.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RenderRequest {
    /// Path to a prepared `.avatar` directory.
    pub avatar_dir: PathBuf,
    /// Path to the input WAV audio file.
    pub audio_wav: PathBuf,
    /// Destination video file path (`.mp4` or `.mov`).
    pub output_video: PathBuf,
    /// Rendering configuration (engine, steps, CFG, enhancement, seed).
    pub config: RenderConfig,
    /// Framing layout and VideoToolbox codec specification.
    #[serde(default)]
    pub output_spec: OutputSpec,
}

/// Response payload for `POST /v1/unload`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UnloadResponse {
    /// Confirmation flag.
    pub unloaded: bool,
    /// Active MLX GPU allocation after cache purge (bytes).
    pub active_memory_bytes: usize,
}

fn default_true() -> bool {
    true
}

enum ActorCmd {
    Health {
        reply: oneshot::Sender<HealthResponse>,
    },
    Prepare {
        req: PrepareRequest,
        reply: oneshot::Sender<Result<AvatarManifest, String>>,
    },
    Render {
        req: RenderRequest,
        reply: oneshot::Sender<Result<RenderStats, String>>,
    },
    Unload {
        reply: oneshot::Sender<UnloadResponse>,
    },
    UpdatePaths {
        paths: ModelPaths,
        reply: oneshot::Sender<()>,
    },
}

/// Cloneable async handle communicating with the dedicated MLX GPU Actor thread.
#[derive(Debug, Clone)]
pub struct GpuActorHandle {
    tx: SyncSender<ActorCmd>,
}

impl GpuActorHandle {
    /// Spawns the dedicated MLX GPU Actor thread, initializes [`LipSyncEngine`], and waits for
    /// readiness before returning.
    ///
    /// # Errors
    ///
    /// Returns an error if the OS thread cannot be spawned or if [`LipSyncEngine::new`] fails.
    pub fn spawn(
        paths: ModelPaths,
        nax_policy: NaxPolicy,
        idle_timeout: Duration,
    ) -> anyhow::Result<Self> {
        let (tx, rx) = mpsc::sync_channel::<ActorCmd>(16);
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<(), String>>(1);

        thread::Builder::new()
            .name("lipsync-gpu-actor".to_owned())
            .spawn(move || {
                let mut engine = match LipSyncEngine::new(paths, nax_policy) {
                    Ok(e) => {
                        let _ = ready_tx.send(Ok(()));
                        e
                    }
                    Err(err) => {
                        let _ = ready_tx.send(Err(err.to_string()));
                        return;
                    }
                };

                let started = Instant::now();
                let mut last_activity = Instant::now();
                let poll = Duration::from_secs(15);

                loop {
                    match rx.recv_timeout(poll) {
                        Ok(ActorCmd::Health { reply }) => {
                            let (active_memory_bytes, peak_memory_bytes) =
                                MemorySnapshot::capture()
                                    .map(|m| (m.active_bytes, m.peak_bytes))
                                    .unwrap_or((0, 0));
                            let rep = engine.runtime().report();
                            let _ = reply.send(HealthResponse {
                                status: "ok".to_owned(),
                                chip: rep.hardware.chip_brand.clone(),
                                mlx_nax_available: rep.mlx_nax_available,
                                loaded_engines: engine.loaded_engines(),
                                active_memory_bytes,
                                peak_memory_bytes,
                                uptime_secs: started.elapsed().as_secs(),
                            });
                        }
                        Ok(ActorCmd::Prepare { req, reply }) => {
                            last_activity = Instant::now();
                            let mut opts = PrepareAvatarOptions::dual_engine(req.name);
                            opts.encode_256 = req.encode_256;
                            opts.encode_512 = req.encode_512;
                            opts.max_frames = req.max_frames;
                            opts.deglare_glasses = req.deglare_glasses;
                            let res = engine
                                .prepare_avatar(&req.source_video, &req.output_dir, &opts)
                                .map_err(|e| e.to_string());
                            let _ = reply.send(res);
                        }
                        Ok(ActorCmd::Render { req, reply }) => {
                            last_activity = Instant::now();
                            let res = engine
                                .render(
                                    &req.avatar_dir,
                                    &req.audio_wav,
                                    &req.output_video,
                                    &req.config,
                                    &req.output_spec,
                                )
                                .map_err(|e| e.to_string());
                            let _ = reply.send(res);
                        }
                        Ok(ActorCmd::Unload { reply }) => {
                            engine.unload_unets();
                            let active_memory_bytes = MemorySnapshot::capture()
                                .map(|m| m.active_bytes)
                                .unwrap_or(0);
                            let _ = reply.send(UnloadResponse {
                                unloaded: true,
                                active_memory_bytes,
                            });
                        }
                        Ok(ActorCmd::UpdatePaths { paths, reply }) => {
                            engine.update_paths(paths);
                            let _ = reply.send(());
                        }
                        Err(RecvTimeoutError::Timeout) => {
                            if !engine.loaded_engines().is_empty()
                                && last_activity.elapsed() >= idle_timeout
                            {
                                info!(
                                    idle_secs = last_activity.elapsed().as_secs(),
                                    "idle timeout reached; unloading U-Nets"
                                );
                                engine.unload_unets();
                            }
                        }
                        Err(RecvTimeoutError::Disconnected) => {
                            debug!("GPU actor channel closed; exiting cleanly");
                            break;
                        }
                    }
                }
            })?;

        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self { tx }),
            Ok(Err(msg)) => {
                error!(error = %msg, "GPU actor initialization failed");
                anyhow::bail!("GPU actor initialization failed: {msg}")
            }
            Err(err) => {
                warn!(error = %err, "GPU actor exited prematurely");
                anyhow::bail!("GPU actor exited before reporting readiness: {err}")
            }
        }
    }

    /// Queries GPU daemon health and resident engine state.
    pub async fn health(&self) -> Result<HealthResponse, String> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(ActorCmd::Health { reply })
            .map_err(|e| format!("GPU actor unavailable: {e}"))?;
        rx.await
            .map_err(|e| format!("GPU actor dropped reply: {e}"))
    }

    /// Runs offline `.avatar` preparation on the GPU actor thread.
    pub async fn prepare(&self, req: PrepareRequest) -> Result<AvatarManifest, String> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(ActorCmd::Prepare { req, reply })
            .map_err(|e| format!("GPU actor unavailable: {e}"))?;
        rx.await
            .map_err(|e| format!("GPU actor dropped reply: {e}"))?
    }

    /// Runs a video render on the GPU actor thread.
    pub async fn render(&self, req: RenderRequest) -> Result<RenderStats, String> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(ActorCmd::Render { req, reply })
            .map_err(|e| format!("GPU actor unavailable: {e}"))?;
        rx.await
            .map_err(|e| format!("GPU actor dropped reply: {e}"))?
    }

    /// Explicitly unloads resident U-Nets from GPU memory.
    pub async fn unload(&self) -> Result<UnloadResponse, String> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(ActorCmd::Unload { reply })
            .map_err(|e| format!("GPU actor unavailable: {e}"))?;
        rx.await
            .map_err(|e| format!("GPU actor dropped reply: {e}"))
    }

    /// Updates discovered model paths on the live GPU engine after an on-demand download.
    pub async fn update_paths(&self, paths: ModelPaths) -> Result<(), String> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(ActorCmd::UpdatePaths { paths, reply })
            .map_err(|e| format!("GPU actor unavailable: {e}"))?;
        rx.await
            .map_err(|e| format!("GPU actor dropped reply: {e}"))
    }
}
