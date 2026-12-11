//! Offline `.avatar` snapshot builder (`prepare_avatar`) and fast runtime loader (`LoadedAvatar`).
//!
//! All filesystem writes occur synchronously during CLI `prepare` or on a dedicated blocking
//! thread (never directly on an async Tokio worker thread).

#![allow(clippy::disallowed_types, clippy::disallowed_methods)]

use std::{
    collections::HashMap,
    fs,
    num::NonZeroU32,
    path::{Path, PathBuf},
};

use half::f16;
use lipsync_rs_core::{
    AffineMatrix2x3, AvatarManifest, MaskMode, PingPongIndex,
    avatar::{
        LATENTS_256_FILENAME, LATENTS_512_FILENAME, MANIFEST_FILENAME, MASKS_FILENAME,
        SOURCE_FRAMES_FILENAME, TRACKING_FILENAME,
    },
};
use lipsync_rs_coreml_face::{CoreMlFaceDetector, FaceLandmarks};
use lipsync_rs_vae::{AutoencoderKl, DEFAULT_MICRO_BATCH_256, DEFAULT_MICRO_BATCH_512};
use mlx_rs::{
    Array, Dtype,
    ops::{concatenate, indexing::IndexOp},
};
use safetensors::{Dtype as StDtype, serialize, tensor::TensorView};
use tracing::debug;

use crate::{
    error::{Result, VideoError},
    geometry::{
        CANONICAL_3PT_LS_420X560, CANONICAL_5PT_256, LS_CROP_H, LS_CROP_W, apply_affine,
        estimate_similarity_2d, latentsync_keep_mask_512, latentsync_mask_latent_64,
        latentsync_paste_mask, rasterize_compact_mouth_mask, rasterize_jaw_mask,
        remove_glasses_blue_glare_rgb24, resize_rgb_bilinear, scale_affine_out,
        smooth_bbox_sequence, smooth_kps3_sequence, smooth_kps5_sequence, warp_affine_rgb_bilinear,
    },
    media::{
        decode_video_rgb24, decode_video_rgb24_capped, encode_source_frames_rgb24_mov,
        transcode_source_frames_mov,
    },
};

/// Options controlling offline `.avatar` snapshot preparation.
#[derive(Debug, Clone)]
pub struct PrepareAvatarOptions {
    /// Human-readable avatar name stored in `manifest.json`.
    pub name: String,
    /// Normalized frame rate (defaults to `25` fps for MuseTalk and LatentSync).
    pub target_fps: u32,
    /// Pre-encode 256x256 MuseTalk 1.5 8-channel latents.
    pub encode_256: bool,
    /// Pre-encode 512x512 LatentSync 1.6 ref/masked/mask latents.
    pub encode_512: bool,
    /// Streaming VAE micro-batch size for 256x256 encoding.
    pub vae_micro_batch_256: usize,
    /// Streaming VAE micro-batch size for 512x512 encoding.
    pub vae_micro_batch_512: usize,
    /// Optional cap on source frames to prepare (useful for quick smoke tests).
    pub max_frames: Option<usize>,
    /// Remove additive blue-violet anti-blue-light screen reflections from eyeglasses.
    pub deglare_glasses: bool,
}

impl PrepareAvatarOptions {
    /// Default full preparation (both MuseTalk 256 and LatentSync 512 latents at 25 fps).
    #[must_use]
    pub fn dual_engine(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            target_fps: 25,
            encode_256: true,
            encode_512: true,
            vae_micro_batch_256: DEFAULT_MICRO_BATCH_256,
            vae_micro_batch_512: DEFAULT_MICRO_BATCH_512,
            max_frames: None,
            deglare_glasses: false,
        }
    }
}

/// Runs Core ML / Apple Vision face tracking, temporal smoothing, jaw mask rasterization, and
/// streaming VAE pre-encoding on `source_video`, writing a portable `.avatar` directory.
///
/// # Errors
///
/// Returns [`VideoError`] if video decoding fails, no face is detected, VAE encoding fails,
/// or output files cannot be written.
pub fn prepare_avatar(
    source_video: &Path,
    output_dir: &Path,
    vae: &AutoencoderKl,
    opts: &PrepareAvatarOptions,
) -> Result<AvatarManifest> {
    if !opts.encode_256 && !opts.encode_512 {
        return Err(VideoError::InvalidAvatar {
            path: output_dir.to_path_buf(),
            reason: "at least one of encode_256 or encode_512 must be true".to_owned(),
        });
    }

    fs::create_dir_all(output_dir).map_err(|source| VideoError::Io {
        path: output_dir.to_path_buf(),
        source,
    })?;

    debug!(
        video = %source_video.display(),
        fps = opts.target_fps,
        "decoding source video for avatar preparation"
    );
    let (meta, mut frames) = decode_video_rgb24(source_video, opts.target_fps)?;
    if let Some(cap) = opts.max_frames
        && cap > 0
        && frames.len() > cap
    {
        frames.truncate(cap);
    }
    let n_frames = frames.len();
    let (w, h) = (meta.width, meta.height);

    // 1. Native Core ML / Vision 76-point face detection across all frames.
    let detector = CoreMlFaceDetector::new();
    let mut detections: Vec<Option<FaceLandmarks>> = Vec::with_capacity(n_frames);
    for frame in &frames {
        detections.push(detector.detect_rgb(frame, w, h)?);
    }

    // Fill any missed frames by carrying the nearest detected frame forward/backward.
    let first_valid =
        detections
            .iter()
            .position(Option::is_some)
            .ok_or_else(|| VideoError::NoFaceDetected {
                path: source_video.to_path_buf(),
            })?;
    let mut resolved: Vec<FaceLandmarks> = Vec::with_capacity(n_frames);
    let mut last_seen =
        detections[first_valid]
            .clone()
            .ok_or_else(|| VideoError::NoFaceDetected {
                path: source_video.to_path_buf(),
            })?;
    for det in detections {
        if let Some(lm) = det {
            last_seen = lm.clone();
            resolved.push(lm);
        } else {
            resolved.push(last_seen.clone());
        }
    }

    // 2. Select most neutral closed-mouth reference frame (smallest lip vertical openness).
    let neutral_frame_idx = resolved
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.lip_openness.total_cmp(&b.lip_openness))
        .map_or(0, |(i, _)| i as u32);
    debug!(
        frames = n_frames,
        neutral_frame_idx, "Core ML face tracking complete"
    );

    // 3. Temporally smooth 5-pt landmarks, LatentSync 3-pt brow/nose landmarks, and bboxes.
    let raw_kps5: Vec<[[f32; 2]; 5]> = resolved.iter().map(|d| d.kps5).collect();
    let raw_ls3: Vec<[[f32; 2]; 3]> = resolved.iter().map(|d| d.ls_align_3pt).collect();
    let raw_bboxes: Vec<[f32; 4]> = resolved.iter().map(|d| d.bbox).collect();
    let smooth_kps5 = smooth_kps5_sequence(&raw_kps5);
    let smooth_ls3 = smooth_kps3_sequence(&raw_ls3);
    let smooth_bboxes = smooth_bbox_sequence(&raw_bboxes);

    if opts.deglare_glasses {
        debug!(frames = n_frames, "removing blue-light eyeglasses glare");
        for (frame, kps5) in frames.iter_mut().zip(smooth_kps5.iter()) {
            remove_glasses_blue_glare_rgb24(frame, w, h, kps5);
        }
    }

    // 4. Compute per-frame affine transforms, aligned crops, and feathered jaw masks.
    let mut m_bg_to_256_all = Vec::with_capacity(n_frames * 6);
    let mut m_bg_to_512_all = Vec::with_capacity(n_frames * 6);
    let mut bboxes_flat = Vec::with_capacity(n_frames * 4);
    let mut masks_256_f16 = Vec::with_capacity(n_frames * 256 * 256);
    let mut compact_masks_256_f16 = Vec::with_capacity(n_frames * 256 * 256);

    let mut crops_256_rgb_01_f16: Vec<f16> = if opts.encode_256 {
        Vec::with_capacity(n_frames * 256 * 256 * 3)
    } else {
        Vec::new()
    };
    let mut crops_512_rgb_01_f16: Vec<f16> = if opts.encode_512 {
        Vec::with_capacity(n_frames * 512 * 512 * 3)
    } else {
        Vec::new()
    };

    let sx_ls = 512.0_f32 / (LS_CROP_W as f32);
    let sy_ls = 512.0_f32 / (LS_CROP_H as f32);

    for i in 0..n_frames {
        let m256 = estimate_similarity_2d(&smooth_kps5[i], &CANONICAL_5PT_256);
        m_bg_to_256_all.extend_from_slice(&m256.coeffs);

        let m_ls_3x4 = estimate_similarity_2d(&smooth_ls3[i], &CANONICAL_3PT_LS_420X560);
        let m_ls_512 = scale_affine_out(m_ls_3x4, sx_ls, sy_ls);
        m_bg_to_512_all.extend_from_slice(&m_ls_512.coeffs);
        bboxes_flat.extend_from_slice(&smooth_bboxes[i]);

        let jaw_mask =
            rasterize_jaw_mask(&resolved[i].jaw_contour, &resolved[i].outer_lips, m256, 256);
        masks_256_f16.extend(jaw_mask.into_iter().map(f16::from_f32));

        let compact_mask = rasterize_compact_mouth_mask(&resolved[i].outer_lips, m256, 256);
        compact_masks_256_f16.extend(compact_mask.into_iter().map(f16::from_f32));

        if opts.encode_256 {
            let crop256 = warp_affine_rgb_bilinear(&frames[i], w, h, m256, 256, 256);
            crops_256_rgb_01_f16.extend(
                crop256
                    .into_iter()
                    .map(|v| f16::from_f32(f32::from(v) / 255.0)),
            );
        }

        if opts.encode_512 {
            // Exact LatentSync 3:4 crop (420x560) resized to 512x512.
            let crop_3x4 =
                warp_affine_rgb_bilinear(&frames[i], w, h, m_ls_3x4, LS_CROP_W, LS_CROP_H);
            let crop512 = resize_rgb_bilinear(&crop_3x4, LS_CROP_W, LS_CROP_H, 512, 512);
            crops_512_rgb_01_f16.extend(
                crop512
                    .into_iter()
                    .map(|v| f16::from_f32(f32::from(v) / 255.0)),
            );
        }
    }

    // 5. Write tracking.safetensors and masks.safetensors.
    write_safetensors(
        &output_dir.join(TRACKING_FILENAME),
        vec![
            (
                "m_bg_to_256",
                StDtype::F32,
                vec![n_frames, 6],
                f32_bytes(&m_bg_to_256_all),
            ),
            (
                "m_bg_to_512",
                StDtype::F32,
                vec![n_frames, 6],
                f32_bytes(&m_bg_to_512_all),
            ),
            (
                "bboxes",
                StDtype::F32,
                vec![n_frames, 4],
                f32_bytes(&bboxes_flat),
            ),
        ],
    )?;

    let ls_paste_512_f16: Vec<f16> = latentsync_paste_mask(512)
        .into_iter()
        .map(f16::from_f32)
        .collect();
    write_safetensors(
        &output_dir.join(MASKS_FILENAME),
        vec![
            (
                "jaw_masks_256",
                StDtype::F16,
                vec![n_frames, 256, 256],
                f16_bytes(&masks_256_f16),
            ),
            (
                "compact_masks_256",
                StDtype::F16,
                vec![n_frames, 256, 256],
                f16_bytes(&compact_masks_256_f16),
            ),
            (
                "paste_mask_512",
                StDtype::F16,
                vec![512, 512],
                f16_bytes(&ls_paste_512_f16),
            ),
        ],
    )?;

    // 6. Streaming VAE pre-encode for MuseTalk 256 (8-ch [masked, ref]).
    if opts.encode_256 {
        debug!("pre-encoding 256x256 MuseTalk 1.5 VAE latents");
        let faces_arr = Array::from_slice(&crops_256_rgb_01_f16, &[n_frames as i32, 256, 256, 3]);
        let upper = faces_arr.index((.., ..128, .., ..));
        let lower_zero =
            Array::zeros::<f32>(&[n_frames as i32, 128, 256, 3])?.as_dtype(Dtype::Float16)?;
        let masked_01 = concatenate(&[&upper, &lower_zero], 1)?;

        let two = Array::from_f32(2.0).as_dtype(Dtype::Float16)?;
        let one = Array::from_f32(1.0).as_dtype(Dtype::Float16)?;
        let masked_norm = masked_01.multiply(&two)?.subtract(&one)?;
        let ref_norm = faces_arr.multiply(&two)?.subtract(&one)?;

        let ml = vae.encode_scaled_mean_nhwc(&masked_norm, opts.vae_micro_batch_256)?;
        let rl = vae.encode_scaled_mean_nhwc(&ref_norm, opts.vae_micro_batch_256)?;
        let latents_256 = concatenate(&[&ml, &rl], -1)?;
        latents_256.eval()?;

        write_safetensors(
            &output_dir.join(LATENTS_256_FILENAME),
            vec![(
                "latents_256",
                StDtype::F16,
                vec![n_frames, 32, 32, 8],
                f16_bytes(latents_256.as_slice::<f16>()),
            )],
        )?;
    }

    // 7. Streaming VAE pre-encode for LatentSync 512 (ref, masked, mask_latents, neutral_ref).
    if opts.encode_512 {
        debug!("pre-encoding 512x512 LatentSync 1.6 VAE latents");
        let faces_arr = Array::from_slice(&crops_512_rgb_01_f16, &[n_frames as i32, 512, 512, 3]);
        let two = Array::from_f32(2.0).as_dtype(Dtype::Float16)?;
        let one = Array::from_f32(1.0).as_dtype(Dtype::Float16)?;
        let ref_norm = faces_arr.multiply(&two)?.subtract(&one)?; // [-1, 1]

        let keep_512: Vec<f16> = latentsync_keep_mask_512()
            .into_iter()
            .map(f16::from_f32)
            .collect();
        let keep_512_arr = Array::from_slice(&keep_512, &[1, 512, 512, 1]);
        // LatentSync convention: masked_pixel_values = pixel_values * keep_mask (0 in [-1, 1]).
        let masked_norm = ref_norm.multiply(&keep_512_arr)?;

        let ref_latents = vae.encode_scaled_mean_nhwc(&ref_norm, opts.vae_micro_batch_512)?;
        let masked_latents = vae.encode_scaled_mean_nhwc(&masked_norm, opts.vae_micro_batch_512)?;

        let keep_64: Vec<f16> = latentsync_mask_latent_64()
            .into_iter()
            .map(f16::from_f32)
            .collect();
        ref_latents.eval()?;
        masked_latents.eval()?;

        let neutral_ref = ref_latents.index((
            neutral_frame_idx as i32..neutral_frame_idx as i32 + 1,
            ..,
            ..,
            ..,
        ));
        neutral_ref.eval()?;

        write_safetensors(
            &output_dir.join(LATENTS_512_FILENAME),
            vec![
                (
                    "ref_latents_512",
                    StDtype::F16,
                    vec![n_frames, 64, 64, 4],
                    f16_bytes(ref_latents.as_slice::<f16>()),
                ),
                (
                    "masked_latents_512",
                    StDtype::F16,
                    vec![n_frames, 64, 64, 4],
                    f16_bytes(masked_latents.as_slice::<f16>()),
                ),
                (
                    "neutral_ref_512",
                    StDtype::F16,
                    vec![1, 64, 64, 4],
                    f16_bytes(neutral_ref.as_slice::<f16>()),
                ),
                (
                    "mask_latent_64",
                    StDtype::F16,
                    vec![1, 64, 64, 1],
                    f16_bytes(&keep_64),
                ),
            ],
        )?;
    }

    // 8. Persist normalized 25 fps source_frames.mov and manifest.json.
    if opts.deglare_glasses || opts.max_frames.is_some() {
        encode_source_frames_rgb24_mov(
            &frames,
            w,
            h,
            opts.target_fps,
            &output_dir.join(SOURCE_FRAMES_FILENAME),
        )?;
    } else {
        transcode_source_frames_mov(
            source_video,
            &output_dir.join(SOURCE_FRAMES_FILENAME),
            opts.target_fps,
        )?;
    }

    let manifest = AvatarManifest::new(
        opts.name.clone(),
        NonZeroU32::new(w).ok_or_else(|| VideoError::InvalidAvatar {
            path: output_dir.to_path_buf(),
            reason: "video width is zero".to_owned(),
        })?,
        NonZeroU32::new(h).ok_or_else(|| VideoError::InvalidAvatar {
            path: output_dir.to_path_buf(),
            reason: "video height is zero".to_owned(),
        })?,
        NonZeroU32::new(opts.target_fps).ok_or_else(|| VideoError::InvalidAvatar {
            path: output_dir.to_path_buf(),
            reason: "target_fps is zero".to_owned(),
        })?,
        NonZeroU32::new(n_frames as u32).ok_or_else(|| VideoError::InvalidAvatar {
            path: output_dir.to_path_buf(),
            reason: "frame_count is zero".to_owned(),
        })?,
        neutral_frame_idx,
        opts.encode_256,
        opts.encode_512,
    );

    let json = serde_json::to_string_pretty(&manifest)?;
    let manifest_path = output_dir.join(MANIFEST_FILENAME);
    fs::write(&manifest_path, json).map_err(|source| VideoError::Io {
        path: manifest_path,
        source,
    })?;

    debug!(dir = %output_dir.display(), "avatar snapshot saved");
    Ok(manifest)
}

/// Pre-encoded 512x512 LatentSync 1.6 tensor cache loaded from `latents_512.safetensors`.
#[derive(Debug)]
pub struct LatentSyncAvatarCache {
    /// Per-frame reference latents `[N, 64, 64, 4]` FP16.
    pub ref_latents_512: Array,
    /// Per-frame masked-mouth latents `[N, 64, 64, 4]` FP16.
    pub masked_latents_512: Array,
    /// Neutral closed-mouth reference latent `[1, 64, 64, 4]` FP16.
    pub neutral_ref_512: Array,
    /// Latent-space keep mask `[1, 64, 64, 1]` FP16 (`1 = keep upper`, `0 = regenerate mouth`).
    pub mask_latent_64: Array,
}

/// Median reference head pose across an `.avatar` clip used by PiP damped head stabilization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnchorPose {
    /// Median face center `(x, y)` in background pixels.
    pub center: [f32; 2],
    /// Median head roll angle in radians (`0` = level eyes).
    pub roll_rad: f32,
    /// Median face bounding-box span in pixels (prevents PiP zoom breathing).
    pub face_span: f32,
}

/// Runtime handle to an opened `.avatar` snapshot directory with precomputed tensors and
/// decoded background frames ready for fast ping-pong rendering.
#[derive(Debug)]
pub struct LoadedAvatar {
    root: PathBuf,
    manifest: AvatarManifest,
    m_bg_to_256: Vec<AffineMatrix2x3>,
    m_bg_to_512: Vec<AffineMatrix2x3>,
    bboxes: Vec<[f32; 4]>,
    anchor_pose: AnchorPose,
    jaw_masks_256: Array,
    compact_masks_256: Option<Array>,
    paste_mask_512: Array,
    latents_256: Option<Array>,
    latents_512: Option<LatentSyncAvatarCache>,
    bg_frames_rgb24: Vec<Vec<u8>>,
    ping_pong: PingPongIndex,
}

impl LoadedAvatar {
    /// Opens an `.avatar` directory, validates its manifest, loads tracking/masks/latents, and
    /// decodes `source_frames.mov` into memory for zero-seek ping-pong playback.
    ///
    /// # Errors
    ///
    /// Returns [`VideoError`] if any required file is missing or malformed.
    pub fn open(dir: &Path) -> Result<Self> {
        Self::open_for_frames(dir, None)
    }

    /// Opens an `.avatar` directory while decoding only the first `max_needed_frames` background
    /// frames when `max_needed_frames < manifest.frame_count` (eliminates unnecessary H.264
    /// decoding when the narration clip is shorter than the `.avatar` loop).
    ///
    /// # Errors
    ///
    /// Returns [`VideoError`] if any required file is missing or malformed.
    pub fn open_for_frames(dir: &Path, max_needed_frames: Option<usize>) -> Result<Self> {
        let manifest_path = dir.join(MANIFEST_FILENAME);
        let raw_json = fs::read_to_string(&manifest_path).map_err(|source| VideoError::Io {
            path: manifest_path,
            source,
        })?;
        let manifest: AvatarManifest = serde_json::from_str(&raw_json)?;
        manifest
            .validate(dir)
            .map_err(|e| VideoError::InvalidAvatar {
                path: dir.to_path_buf(),
                reason: e.to_string(),
            })?;

        let n = manifest.frame_count.get() as usize;

        let tracking = Array::load_safetensors(dir.join(TRACKING_FILENAME))?;
        let m_bg_to_256 = load_affine_vec(&tracking, "m_bg_to_256", n, dir)?;
        let m_bg_to_512 = load_affine_vec(&tracking, "m_bg_to_512", n, dir)?;
        let bboxes = load_bbox_vec(&tracking, "bboxes", n, dir)?;

        let mut masks = Array::load_safetensors(dir.join(MASKS_FILENAME))?;
        let jaw_masks_256 =
            masks
                .remove("jaw_masks_256")
                .ok_or_else(|| VideoError::InvalidAvatar {
                    path: dir.to_path_buf(),
                    reason: "masks.safetensors missing `jaw_masks_256`".to_owned(),
                })?;
        let compact_masks_256 = masks.remove("compact_masks_256");
        let paste_mask_512 =
            masks
                .remove("paste_mask_512")
                .ok_or_else(|| VideoError::InvalidAvatar {
                    path: dir.to_path_buf(),
                    reason: "masks.safetensors missing `paste_mask_512`".to_owned(),
                })?;

        let anchor_pose = compute_anchor_pose(&m_bg_to_256, &bboxes);

        let latents_256 = if manifest.has_latents_256 {
            let mut m = Array::load_safetensors(dir.join(LATENTS_256_FILENAME))?;
            Some(
                m.remove("latents_256")
                    .ok_or_else(|| VideoError::InvalidAvatar {
                        path: dir.to_path_buf(),
                        reason: "latents_256.safetensors missing `latents_256`".to_owned(),
                    })?,
            )
        } else {
            None
        };

        let latents_512 = if manifest.has_latents_512 {
            let mut m = Array::load_safetensors(dir.join(LATENTS_512_FILENAME))?;
            let mut take = |key: &str| -> Result<Array> {
                m.remove(key).ok_or_else(|| VideoError::InvalidAvatar {
                    path: dir.to_path_buf(),
                    reason: format!("latents_512.safetensors missing `{key}`"),
                })
            };
            Some(LatentSyncAvatarCache {
                ref_latents_512: take("ref_latents_512")?,
                masked_latents_512: take("masked_latents_512")?,
                neutral_ref_512: take("neutral_ref_512")?,
                mask_latent_64: take("mask_latent_64")?,
            })
        } else {
            None
        };

        let decode_cap = max_needed_frames.filter(|&cap| cap > 0 && cap < n);
        let target_bg_len = decode_cap.unwrap_or(n);
        let (_, mut bg_frames_rgb24) = decode_video_rgb24_capped(
            &dir.join(SOURCE_FRAMES_FILENAME),
            manifest.fps.get(),
            decode_cap,
        )?;
        if bg_frames_rgb24.len() > target_bg_len {
            bg_frames_rgb24.truncate(target_bg_len);
        }
        while bg_frames_rgb24.len() < target_bg_len {
            if let Some(last) = bg_frames_rgb24.last().cloned() {
                bg_frames_rgb24.push(last);
            } else {
                break;
            }
        }

        let ping_pong = PingPongIndex::new(manifest.frame_count);

        Ok(Self {
            root: dir.to_path_buf(),
            manifest,
            m_bg_to_256,
            m_bg_to_512,
            bboxes,
            anchor_pose,
            jaw_masks_256,
            compact_masks_256,
            paste_mask_512,
            latents_256,
            latents_512,
            bg_frames_rgb24,
            ping_pong,
        })
    }

    /// Root `.avatar` directory path.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Avatar manifest metadata.
    #[must_use]
    pub const fn manifest(&self) -> &AvatarManifest {
        &self.manifest
    }

    /// Maps an arbitrary output timeline frame index `t` into a seamless ping-pong source frame
    /// index in `0..frame_count`.
    #[must_use]
    pub const fn ping_pong_frame(&self, timeline_idx: usize) -> usize {
        self.ping_pong.map(timeline_idx)
    }

    /// Returns the `bg -> 256x256 face` affine transform for source frame `src_idx`.
    #[must_use]
    pub fn affine_256(&self, src_idx: usize) -> AffineMatrix2x3 {
        self.m_bg_to_256[src_idx]
    }

    /// Returns the `bg -> 512x512 face` affine transform (with 3:4 aspect ratio baked in) for
    /// source frame `src_idx`.
    #[must_use]
    pub fn affine_512(&self, src_idx: usize) -> AffineMatrix2x3 {
        self.m_bg_to_512[src_idx]
    }

    /// Returns the smoothed face bounding box `[x1, y1, x2, y2]` for source frame `src_idx`.
    #[must_use]
    pub fn bbox(&self, src_idx: usize) -> [f32; 4] {
        self.bboxes[src_idx]
    }

    /// Returns the `RGB24` background frame slice for source frame `src_idx`.
    #[must_use]
    pub fn bg_frame_rgb24(&self, src_idx: usize) -> &[u8] {
        let idx = src_idx.min(self.bg_frames_rgb24.len().saturating_sub(1));
        &self.bg_frames_rgb24[idx]
    }

    /// Returns the median head pose across the avatar clip for PiP stabilization.
    #[must_use]
    pub const fn anchor_pose(&self) -> AnchorPose {
        self.anchor_pose
    }

    /// Returns the `[256, 256]` FP16 feathered jaw mask for source frame `src_idx`.
    #[must_use]
    pub fn jaw_mask_256(&self, src_idx: usize) -> Array {
        self.jaw_masks_256.index((src_idx as i32, .., ..))
    }

    /// Returns the `[256, 256]` FP16 mask for `mode` (`CompactMouth` falls back to `FullJaw`
    /// for older `.avatar` snapshots created before `compact_masks_256` existed).
    #[must_use]
    pub fn mask_256(&self, src_idx: usize, mode: MaskMode) -> Array {
        match mode {
            MaskMode::CompactMouth => self.compact_masks_256.as_ref().map_or_else(
                || self.jaw_mask_256(src_idx),
                |m| m.index((src_idx as i32, .., ..)),
            ),
            _ => self.jaw_mask_256(src_idx),
        }
    }

    /// Returns the `[512, 512]` FP16 feathered LatentSync paste mask.
    #[must_use]
    pub const fn paste_mask_512(&self) -> &Array {
        &self.paste_mask_512
    }

    /// Returns the `[N, 32, 32, 8]` FP16 MuseTalk latents cache, if prepared.
    #[must_use]
    pub const fn latents_256(&self) -> Option<&Array> {
        self.latents_256.as_ref()
    }

    /// Returns the LatentSync 512 latent cache, if prepared.
    #[must_use]
    pub const fn latents_512(&self) -> Option<&LatentSyncAvatarCache> {
        self.latents_512.as_ref()
    }
}

fn load_affine_vec(
    map: &HashMap<String, Array>,
    key: &str,
    n: usize,
    dir: &Path,
) -> Result<Vec<AffineMatrix2x3>> {
    let arr = map.get(key).ok_or_else(|| VideoError::InvalidAvatar {
        path: dir.to_path_buf(),
        reason: format!("tracking.safetensors missing `{key}`"),
    })?;
    arr.eval()?;
    let slice = arr.as_slice::<f32>();
    if slice.len() != n * 6 {
        return Err(VideoError::InvalidAvatar {
            path: dir.to_path_buf(),
            reason: format!(
                "`{key}` length mismatch: expected {}, got {}",
                n * 6,
                slice.len()
            ),
        });
    }
    Ok(slice
        .as_chunks::<6>()
        .0
        .iter()
        .map(|&coeffs| AffineMatrix2x3 { coeffs })
        .collect())
}

fn load_bbox_vec(
    map: &HashMap<String, Array>,
    key: &str,
    n: usize,
    dir: &Path,
) -> Result<Vec<[f32; 4]>> {
    let arr = map.get(key).ok_or_else(|| VideoError::InvalidAvatar {
        path: dir.to_path_buf(),
        reason: format!("tracking.safetensors missing `{key}`"),
    })?;
    arr.eval()?;
    let slice = arr.as_slice::<f32>();
    if slice.len() != n * 4 {
        return Err(VideoError::InvalidAvatar {
            path: dir.to_path_buf(),
            reason: format!(
                "`{key}` length mismatch: expected {}, got {}",
                n * 4,
                slice.len()
            ),
        });
    }
    Ok(slice.as_chunks::<4>().0.to_vec())
}

fn f32_bytes(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 4);
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn f16_bytes(data: &[f16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 2);
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn compute_anchor_pose(m_bg_to_256: &[AffineMatrix2x3], bboxes: &[[f32; 4]]) -> AnchorPose {
    let mut xs = Vec::with_capacity(m_bg_to_256.len());
    let mut ys = Vec::with_capacity(m_bg_to_256.len());
    let mut rolls = Vec::with_capacity(m_bg_to_256.len());
    let mut spans = Vec::with_capacity(bboxes.len());

    for (m, bb) in m_bg_to_256.iter().zip(bboxes.iter()) {
        if let Some(inv) = m.invert() {
            let nose = apply_affine(inv, [128.0, 128.0]);
            xs.push(nose[0]);
            ys.push(nose[1]);
        } else {
            xs.push(0.5 * (bb[0] + bb[2]));
            ys.push(0.5 * (bb[1] + bb[3]));
        }
        // `m` rotates tilted source eyes to horizontal, so `-atan2(c, a)` is the source roll.
        rolls.push(-m.coeffs[3].atan2(m.coeffs[0]));
        let bw = (bb[2] - bb[0]).max(32.0);
        let bh = (bb[3] - bb[1]).max(32.0);
        spans.push(bw.max(bh));
    }

    AnchorPose {
        center: [median(&mut xs), median(&mut ys)],
        roll_rad: median(&mut rolls),
        face_span: median(&mut spans).max(32.0),
    }
}

fn median(vals: &mut [f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(f32::total_cmp);
    vals[vals.len() / 2]
}

fn write_safetensors(
    path: &Path,
    tensors: Vec<(&str, StDtype, Vec<usize>, Vec<u8>)>,
) -> Result<()> {
    let views: Vec<(&str, TensorView<'_>)> = tensors
        .iter()
        .map(|(name, dtype, shape, bytes)| {
            TensorView::new(*dtype, shape.clone(), bytes).map(|v| (*name, v))
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let bytes = serialize(views, None)?;
    fs::write(path, bytes).map_err(|source| VideoError::Io {
        path: path.to_path_buf(),
        source,
    })
}
