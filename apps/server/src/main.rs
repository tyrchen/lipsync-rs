//! Entry point for the lipsync-rs server.

mod telemetry;

use lipsync_rs_core::VERSION;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    telemetry::init()?;
    tracing::info!(version = VERSION, "server started");
    Ok(())
}
