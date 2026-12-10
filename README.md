# lipsync-rs

Apple Silicon local lip-sync digital human engine and reusable Rust crates supporting **MuseTalk 1.5 V2** (256px realtime PiP, MIT weights) and **LatentSync 1.6** (512px high-definition lips, OpenRAIL++ weights).

Design specification: `clade:RFC-87` · Benchmarks & visual A/B: `clade:RES-176`.

## Workspace Layout (M0)

- `crates/core` (`lipsync-rs-core`): Engine configs, `.avatar` snapshot manifest, ping-pong frame indexer, PiP & VideoToolbox output specs (`#![forbid(unsafe_code)]`).
- `crates/runtime` (`lipsync-rs-runtime`): Apple Silicon GPU detection, M5 NAX startup audit, and MLX unified memory guardrails (`#![forbid(unsafe_code)]`).
- `crates/loader` (`lipsync-rs-loader`): Selective Hugging Face manifests (pruning 4.3 GB of LatentSync training artifacts), zero-overhead safetensors header inspector, FP16 enforcement, and SD 1.5 L0 `head_dim 40 -> 64` pre-alignment.
- `apps/cli` (`lipsync`): Local CLI (`doctor`, `inspect-weights`, `model-info`).
- `apps/server` (`lipsync-rs-server`): Persistent local inference daemon scaffold.

## Quick Start (Apple Silicon)

```bash
# 1. Fetch & patch mlx-rs 0.34 against MLX 0.32.5 (M5 NAX enabled)
make setup-mlx-0325

# 2. Verify Apple Silicon GPU & M5 NAX runtime
make doctor

# 3. Inspect a local safetensors checkpoint without loading tensor payloads
cargo run --release -p lipsync-rs-cli -- inspect-weights path/to/unet.safetensors

# 4. Run full formatting, clippy, and test gates
make lint && make test
```

## License

Repository source code is MIT-licensed. Model weights are fetched on demand by the user from Hugging Face under their respective upstream licenses (`MuseTalk 1.5`: MIT; `LatentSync 1.6`: OpenRAIL++).
