# lipsync-rs

Pure-Rust, Apple Silicon local lip-sync digital human engine and reusable crate workspace built on **MLX 0.32.5 (Metal 4 NAX)**, custom **Metal (MSL)** fused kernels, native **Apple Vision / Core ML** 76-point face tracking, and hardware **VideoToolbox** encoding (including transparent circular and rounded-rectangle **HEVC with Alpha** / **ProRes 4444** Picture-in-Picture overlays).

Supports two complementary engines over a single shared FP16 **Whisper-tiny** audio encoder (`15.7 MiB`) and **SD 1.5 VAE** (`sd-vae-ft-mse`, `159.6 MiB`):

| Engine | Resolution | Mode | Best For | Weight License | M5 Pro E2E Throughput (160f / 6.4s) | Peak GPU RAM |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **MuseTalk 1.5 V2** | 256×256 | Single-step 2D U-Net + 5-pt upright align + jaw mask + luma CAS | Fast PiP overlays, high-volume batch narration | MIT | **18.83 fps** warm / **17.11 fps** CLI (320px HEVC-Alpha PiP) · **16.09 fps** (720p H.264) | **6.19 GiB** |
| **MuseTalk 1.5 + MLX GFPGAN** | 256→512px | Native MLX BF16 batched GFPGAN v1.4 (`batch=8`, fused Metal 2× bilinear kernels, `20.4 fps` stage) | Broadcast-sharp PiP lips, teeth & chin (`5.1×–5.4×` faster than Core ML) | MIT | **10.11 fps** warm / **9.48 fps** CLI (320px HEVC-Alpha PiP) | **6.36 GiB** |
| **LatentSync 1.6** | 512×512 | 13-ch 3D U-Net + AnimateDiff temporal attention + 10-step DPM-Solver++ + Dynamic CFG `2.5→1.0` + DeepCache `interval=3` | Close-up HD hero shots, photorealistic lips & teeth (`2.74×` faster than 16-step full CFG) | OpenRAIL++ | **1.19 fps** (720p H.264, `135s` wall) | **6.99 GiB** *(86% lower than 49.5 GiB PyTorch MPS)* |

## Architecture & Workspace Crates

External Rust applications can embed the full dual-engine pipeline via a single dependency on `lipsync-rs-engine`, or consume individual crates directly:

- `crates/core` (`lipsync-rs-core`): Shared domain types (`EngineKind`, `RenderConfig`, `GuidanceSchedule`, `PipLayout`, `VideoCodec`, `AvatarManifest`, `PingPongIndex`).
- `crates/runtime` (`lipsync-rs-runtime`): Apple Silicon chip/GPU generation detection, M5+ Metal 4 NAX `mlx.metallib` audit, and unified memory guardrails.
- `crates/loader` (`lipsync-rs-loader`): Hugging Face downloader (skips 4.3 GB of non-inference LatentSync training artifacts), zero-RAM safetensors header auditor, strict FP16 casting, and load-time SD 1.5 L0 `head_dim 40 -> 64` FlashAttention NAX pre-alignment.
- `crates/kernels` (`lipsync-rs-kernels`): Custom Metal (MSL) kernels — fused 32-group NHWC `GroupNorm` / `GroupNorm + SiLU`, single-pass NHWC 2× bilinear upsample/downsample (`align_corners=False`), and single-pass inverse-affine warp + jaw mask blend + luma CAS + RGBA PiP alpha mask.
- `crates/audio` (`lipsync-rs-audio`): Pure-Rust WAV resampler (`hound`), exact HF Slaney 80-bin Log-Mel spectrogram, 4-layer Whisper-tiny encoder, and MuseTalk/LatentSync feature window slicing.
- `crates/vae` (`lipsync-rs-vae`): Shared FP16 NHWC `AutoencoderKL` with streaming micro-batch encode/decode and fused Metal GroupNorm.
- `crates/musetalk` (`lipsync-rs-musetalk`): MuseTalk 1.5 V2 single-step 2D U-Net, pipeline, and native MLX BF16 batched `GFPGANv1.4` 512px face enhancer (`GfpganMlxEnhancer`).
- `crates/latentsync` (`lipsync-rs-latentsync`): LatentSync 1.6 13-channel 3D U-Net with strictly FP16 AnimateDiff temporal positional encodings, DeepCache cross-step reuse (`cache_branch_id=0`), `DDIM` & 2nd-order `DPM-Solver++` samplers, and Dynamic CFG scheduling.
- `crates/coreml-face` (`lipsync-rs-coreml-face`): Native macOS Apple Vision / Core ML (ANE) 76-point face & eyebrow/jawline/lip landmark detector (zero ONNXRuntime, zero extra model downloads).
- `crates/video` (`lipsync-rs-video`): Umeyama 2D similarity alignment, temporal smoothing, jaw/LatentSync mask rasterization, `.avatar` snapshot builder/loader, GPU Metal compositor, and VideoToolbox media I/O.
- `crates/engine` (`lipsync-rs-engine`): Unified `LipSyncEngine` facade sharing VAE + Whisper across both engines with lazy U-Net loading and idle memory unloading.
- `crates/studio` (`lipsync-rs-studio`): Embedded bilingual **Lipsync Studio** WebUI (`/`), interactive API docs (`/docs`), webcam avatar recorder & library, local `voxcpm-rs` voice-clone bridge, async render jobs, HTTP Range streaming, and dedicated MLX GPU Actor.
- `apps/cli` (`lipsync`): Unified single-binary CLI with embedded Studio (`lipsync` / `lipsync studio` / `lipsync daemon {start,stop,status,logs}` / `lipsync prepare` / `lipsync render` / `lipsync avatars` / `lipsync download` / `lipsync doctor`).
- `apps/server` (`lipsync-rs-server`): Thin standalone daemon wrapper around `lipsync-rs-studio`.

## Quick Start (One-Line Install & Zero-Config Studio)

Download the Apple Developer ID signed macOS Apple Silicon binary (includes matching `mlx.metallib` and embedded Studio WebUI) from the [project website](https://tyrchen.github.io/lipsync-rs/):

```bash
# Requires ffmpeg (`brew install ffmpeg`)
curl -fsSL https://tyrchen.github.io/lipsync-rs/install.sh | sh

# Launch Lipsync Studio (auto-downloads MuseTalk 1.5 FP16 + MLX GFPGAN v1.4 on first run & opens browser!)
lipsync
```

Or manage it as a background daemon (just like `voxcpm daemon`):

```bash
lipsync daemon start --open
lipsync daemon status
lipsync daemon stop
```

### Build from Source (Apple Silicon macOS)

```bash
# Requires Xcode + ffmpeg (VideoToolbox) + Rust 2024 toolchain
cargo build --release --bin lipsync
```

### CLI Subcommands (Sensible Defaults Everywhere)

```bash
# 1. Verify Apple Silicon & Metal 4 NAX
lipsync doctor

# 2. Prepare a reusable .avatar snapshot into ~/.lipsync-rs/avatars/<name>
#    (eyeglasses blue-glare removal enabled by default; auto-downloads VAE if needed)
lipsync prepare avatar_source.mov

# 3. List local avatars
lipsync avatars

# 4. Render directly from narration text using your local voxcpm-rs cloned voice!
lipsync render \
  --avatar avatar_source \
  --text "大家好，欢迎来到我的技术频道！" \
  --voice tyr_studio_podcast \
  --gfpgan

# 5. Or render from a WAV file (defaults: tech-talk preset, 320px circular HEVC-Alpha PiP)
lipsync render --avatar avatar_source --audio narration.wav

# 6. High-definition 512px LatentSync 1.6 full-frame render
#    (10 steps DPM-Solver++, Dynamic CFG 2.5->1.0 [7 early steps], DeepCache interval=3)
lipsync render --avatar avatar_source --audio narration.wav --engine latentsync
```

## Development Gates

```bash
make fmt
make lint
make test
```

## License

Code is licensed under the MIT License. Downloaded model weights retain their respective upstream licenses (MuseTalk 1.5: MIT; GFPGAN v1.4: Apache-2.0; LatentSync 1.6: OpenRAIL++).
