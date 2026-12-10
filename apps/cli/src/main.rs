//! `lipsync` CLI binary for Apple Silicon local lip-sync engines (`clade:RFC-87`).

#![forbid(unsafe_code)]

use std::{
    io::{self, Write},
    path::PathBuf,
};

use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use lipsync_rs_core::EngineKind;
use lipsync_rs_loader::{inspect_safetensors_header, repo_spec_for};
use lipsync_rs_runtime::{NaxPolicy, RuntimeSession};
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

#[derive(Debug, Subcommand)]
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
}

fn main() -> Result<()> {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn"));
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
    }

    Ok(())
}
