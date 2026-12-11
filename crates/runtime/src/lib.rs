//! Safe Apple Silicon MLX runtime initialization, M5 NAX verification, and memory controls.
//!
//! All modules in this crate uphold `#![forbid(unsafe_code)]`, delegating Metal/MLX calls
//! strictly through `mlx-rs 0.34` (linked against MLX `0.32.5+` with M5 NAX enabled).

#![forbid(unsafe_code)]

pub mod error;
pub mod hardware;
pub mod memory;
pub mod nax;

pub use error::{Result, RuntimeError};
pub use hardware::{AppleGpuGen, HostHardware};
pub use memory::{MemorySnapshot, clear_and_reset_peak, configure_memory_limits};
pub use nax::{NAX_GEMM_SYMBOL, NaxAuditReport, NaxPolicy, NaxStatus, audit_nax};
use serde::{Deserialize, Serialize};
use tracing::{debug, warn};

/// Startup summary returned by [`RuntimeSession::initialize`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct RuntimeReport {
    /// Detected Apple Silicon hardware.
    pub hardware: HostHardware,
    /// Active Metal library NAX kernel audit result.
    pub nax: NaxAuditReport,
    /// Whether the loaded MLX Metal backend reports runtime NAX availability.
    pub mlx_nax_available: bool,
    /// Unified memory snapshot immediately after initialization.
    pub memory: MemorySnapshot,
}

/// Active Apple Silicon MLX runtime handle with configured memory guardrails.
#[derive(Debug)]
pub struct RuntimeSession {
    report: RuntimeReport,
}

impl RuntimeSession {
    /// Initializes the MLX GPU backend, enforces `nax_policy`, and applies optional wired/cache
    /// limits.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError::NaxMissing`] when `nax_policy` is [`NaxPolicy::Require`] on an
    /// M5+ host whose `mlx.metallib` lacks NAX kernels, or [`RuntimeError::Mlx`] on MLX errors.
    pub fn initialize(
        nax_policy: NaxPolicy,
        wired_limit_gib: Option<usize>,
        cache_limit_gib: Option<usize>,
    ) -> Result<Self> {
        let hardware = HostHardware::detect();
        let nax = audit_nax(&hardware)?;
        let mlx_nax_available = mlx_rs::metal::is_nax_available().unwrap_or(false);

        if hardware.is_nax_capable() && nax.status == NaxStatus::Missing {
            match nax_policy {
                NaxPolicy::Require => {
                    return Err(RuntimeError::NaxMissing {
                        chip: hardware.chip_brand,
                        metallib_path: nax.metallib_path,
                    });
                }
                NaxPolicy::Warn => {
                    warn!(
                        chip = %hardware.chip_brand,
                        metallib = ?nax.metallib_path,
                        "M5+ host detected but active mlx.metallib lacks NAX kernels; rebuild with MACOSX_DEPLOYMENT_TARGET=26.2"
                    );
                }
            }
        }

        let gib = 1024_usize * 1024 * 1024;
        configure_memory_limits(
            wired_limit_gib.map(|g| g.saturating_mul(gib)),
            cache_limit_gib.map(|g| g.saturating_mul(gib)),
        )?;

        let memory = MemorySnapshot::capture()?;
        debug!(
            chip = %hardware.chip_brand,
            nax_status = ?nax.status,
            mlx_nax_available,
            mem_limit_mb = memory.memory_limit_bytes / (1024 * 1024),
            "lipsync-rs MLX runtime initialized"
        );

        Ok(Self {
            report: RuntimeReport {
                hardware,
                nax,
                mlx_nax_available,
                memory,
            },
        })
    }

    /// Startup hardware, NAX, and memory report.
    #[must_use]
    pub const fn report(&self) -> &RuntimeReport {
        &self.report
    }
}
