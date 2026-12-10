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
- `apps/cli` (`lipsync`): Full-featured CLI (`doctor`, `model-info`, `inspect-weights`, `download`, `prepare`, `render`).
- `apps/server` (`lipsync-rs-server`): Persistent local HTTP daemon (`axum`) with embedded bilingual **Lipsync Studio** WebUI (`/`), interactive API docs (`/docs`), webcam avatar recorder & library, local `voxcpm-rs` TTS voice-clone bridge, async render jobs, HTTP Range video streaming, and a dedicated MLX GPU Actor thread with automatic idle U-Net unloading.

## Quick Start

### 1. Build (Apple Silicon macOS)

```bash
# Requires Xcode + ffmpeg (VideoToolbox) + Rust 2024 toolchain
cargo build --release --bin lipsync --bin lipsync-rs-server
```

### 2. Verify Apple Silicon & Metal 4 NAX

```bash
lipsync doctor --require-nax
```

### 3. Prepare a Portable `.avatar` Snapshot Once (Native Core ML)

Runs Apple Vision / Core ML 76-point face tracking (~135 fps on M5 Pro), automatically selects the most neutral closed-mouth reference frame, and pre-encodes both 256×256 and 512×512 VAE latent caches:

```bash
lipsync prepare avatar_source.mp4 \
  --out ./my_avatar.avatar \
  --name my_avatar \
  --deglare-glasses \
  --models-dir ./weights
```

### 4. Render Full-Frame or Transparent PiP Overlays

```bash
# Calm Tech-Talk 320px circular transparent PiP (.mov, HEVC-Alpha, ~18.3 fps on M5 Pro)
# Compact mouth mask preserves HD chin/cheeks; damped lips + 3-frame smooth + fixed desk camera
lipsync render \
  --avatar ./my_avatar.avatar \
  --audio narration_48k.wav \
  --out overlay_pip.mov \
  --engine musetalk \
  --preset tech-talk \
  --pip circle:320 \
  --codec hevc-alpha \
  --models-dir ./weights

# Broadcast-grade 512px lower-lip/teeth restoration via native MLX BF16 batched GFPGAN
# (auto-selects `gfpgan-mlx/gfpgan_v1.4_mlx.safetensors`, falls back to Core ML `.mlmodelc`)
lipsync render \
  --avatar ./my_avatar.avatar \
  --audio narration_48k.wav \
  --out overlay_pip_gfpgan.mov \
  --engine musetalk \
  --preset tech-talk \
  --gfpgan \
  --gfpgan-blend 0.80 \
  --pip circle:320 \
  --codec hevc-alpha \
  --models-dir ./weights

# High-definition 512px LatentSync 1.6 full-frame render
# (10 steps DPM-Solver++, Dynamic CFG 2.5->1.0 [7 early steps], DeepCache interval=3)
lipsync render \
  --avatar ./my_avatar.avatar \
  --audio narration_48k.wav \
  --out hero_hd.mp4 \
  --engine latentsync \
  --models-dir ./weights
```

### 5. Launch the Built-in Local Lipsync Studio & GPU Daemon (`lipsync-rs-server`)

`lipsync-rs-server` embeds a zero-dependency bilingual **Lipsync Studio** WebUI (`http://127.0.0.1:8787/`) and interactive API reference (`/docs`):

- **Avatars Library & Webcam Recorder**: Record a 10–15s speaking clip directly from your Mac webcam (with face-framing guide, 3s countdown, and `--deglare-glasses` toggle), upload `.mov`/`.mp4`, or import an existing `.avatar` directory.
- **Native `voxcpm-rs` Voice-Clone Bridge**: Auto-discovers your local `voxcpm` daemon (`~/.voxcpm/daemon.json` or `http://127.0.0.1:8080`), lists your saved cloned voices, previews synthesized narration, and runs **Text → VoxCPM Cloned Voice → Lip-Sync Video** in one click (also supports uploading audio or browser mic recording).
- **Preview Stage & Clip History**: Plays generated clips with HTTP Range scrubbing, a transparent checkerboard backdrop switcher for HEVC-Alpha circular PiP inspection, and one-click download.

```bash
# Launch Lipsync Studio and open in your browser automatically
lipsync-rs-server \
  --models-dir ./weights \
  --data-dir ~/.lipsync-rs \
  --bind 127.0.0.1:8787 \
  --open
```

Direct REST API calls remain available alongside the Studio UI:

```bash
# Health check
curl http://127.0.0.1:8787/v1/health

# Warm render via HTTP JSON
curl -X POST http://127.0.0.1:8787/v1/render \
  -H "Content-Type: application/json" \
  -d '{
    "avatarDir": "./my_avatar.avatar",
    "audioWav": "./narration_48k.wav",
    "outputVideo": "./pip_rounded.mov",
    "config": {
      "engine": "museTalkV15",
      "resolution": 256,
      "steps": 1,
      "sampler": "ddim",
      "guidance": { "kind": "fixed", "scale": 1.0 },
      "referencePolicy": "sameTimestampFrame",
      "enhance": { "mode": "lumaCas", "strength": 0.7 },
      "seed": 1247,
      "vaeDecodeBatch": 8
    },
    "outputSpec": {
      "layout": { "shape": "roundedRect", "width": 320, "height": 320, "radius": 36 },
      "codec": "hevcAlpha"
    }
  }'
```

## Development Gates

```bash
make fmt
make lint
make test
```

## License

Code is licensed under the MIT License. Downloaded model weights retain their respective upstream licenses (MuseTalk 1.5: MIT; LatentSync 1.6: OpenRAIL++).
