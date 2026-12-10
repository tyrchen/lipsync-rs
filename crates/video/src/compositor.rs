//! Single-pass GPU Metal compositor fusing inverse-affine face paste-back, feathered jawline
//! blending, dual-radius luma CAS detail boost, damped PiP head stabilization, and
//! circular/rounded-rect RGBA PiP framing.

use lipsync_rs_core::{AffineMatrix2x3, PipLayout};
use lipsync_rs_kernels::{PipKernelMode, warp_affine_jaw_cas_pip_rgba};
use mlx_rs::{
    Array, Dtype,
    ops::{
        broadcast_to,
        indexing::{IndexOp, NewAxis},
    },
};

use crate::{
    avatar_store::AnchorPose,
    error::Result,
    geometry::{apply_affine, compose_affine, resize_rgb_bilinear, warp_affine_rgb_bilinear},
};

/// Computes the output `(width, height)` in pixels for `layout` given source frame dimensions.
#[must_use]
pub const fn output_dimensions(src_w: u32, src_h: u32, layout: PipLayout) -> (u32, u32) {
    match layout {
        PipLayout::FullFrame => (src_w, src_h),
        PipLayout::Circle { diameter } => (diameter.get(), diameter.get()),
        PipLayout::RoundedRect { width, height, .. } => (width.get(), height.get()),
        _ => (src_w, src_h),
    }
}

/// Upscales a `[H, W]` FP16 mask array to `[2H, 2W]` FP16 purely on GPU via MLX 2x repeat
/// (zero CPU round-trip; the mask is already smoothly feathered so 2x GPU upscale preserves
/// exact soft edges when pairing 256x256 avatar masks with 512x512 GFPGAN enhanced faces).
///
/// # Errors
///
/// Propagates MLX evaluation errors.
pub fn upscale_mask_2x_f16(mask_f16: &Array) -> Result<Array> {
    let s = mask_f16.shape();
    let (h, w) = (s[0], s[1]);
    let expanded = mask_f16.index((.., NewAxis, .., NewAxis));
    let up = broadcast_to(&expanded, &[h, 2, w, 2])?.reshape(&[h * 2, w * 2])?;
    Ok(up)
}

/// Composites one generated face (`[FH, FW, 3]` FP16 RGB in `[0, 1]`) onto its background
/// `RGB24` frame using the custom Metal kernel, returning tightly-packed `RGBA8` pixels ready
/// for [`crate::VideoWriter::write_rgba_frame`].
///
/// - For [`PipLayout::FullFrame`], blends directly onto the full-resolution source frame.
/// - For [`PipLayout::Circle`] / [`PipLayout::RoundedRect`], crops a head-and-shoulders window with
///   optional damped head stabilization (`stabilize` in `0.0..=1.0`, counter-rotating excess head
///   tilt and stabilizing PiP framing), updates the affine matrix analytically so the GPU kernel
///   samples directly at output resolution with zero double-resampling of the generated face, and
///   emits an anti-aliased alpha channel.
///
/// # Errors
///
/// Propagates [`crate::VideoError::Kernel`] or [`crate::VideoError::Mlx`] on GPU failure.
#[allow(clippy::too_many_arguments)]
pub fn compose_frame_rgba(
    bg_rgb24: &[u8],
    bg_w: u32,
    bg_h: u32,
    face_rgb_01_f16: &Array,
    jaw_mask_f16: &Array,
    m_bg_to_face: AffineMatrix2x3,
    m_bg_to_256: AffineMatrix2x3,
    face_bbox: [f32; 4],
    anchor_pose: AnchorPose,
    stabilize: f32,
    cas_strength: f32,
    layout: PipLayout,
) -> Result<Vec<u8>> {
    let rgba_arr = compose_frame_rgba_array(
        bg_rgb24,
        bg_w,
        bg_h,
        face_rgb_01_f16,
        jaw_mask_f16,
        m_bg_to_face,
        m_bg_to_256,
        face_bbox,
        anchor_pose,
        stabilize,
        cas_strength,
        layout,
    )?;
    rgba_arr.eval()?;
    Ok(rgba_arr.as_slice::<u8>().to_vec())
}

/// Builds the lazy MLX GPU `[out_h, out_w, 4]` `uint8` RGBA compositing graph for one frame
/// without forcing an immediate `eval()`, allowing callers to batch-evaluate an entire chunk
/// of composited frames in one Metal command buffer.
///
/// # Errors
///
/// Propagates [`crate::VideoError::Kernel`] or [`crate::VideoError::Mlx`] on GPU failure.
#[allow(clippy::too_many_arguments)]
pub fn compose_frame_rgba_array(
    bg_rgb24: &[u8],
    bg_w: u32,
    bg_h: u32,
    face_rgb_01_f16: &Array,
    jaw_mask_f16: &Array,
    m_bg_to_face: AffineMatrix2x3,
    m_bg_to_256: AffineMatrix2x3,
    face_bbox: [f32; 4],
    anchor_pose: AnchorPose,
    stabilize: f32,
    cas_strength: f32,
    layout: PipLayout,
) -> Result<Array> {
    let (out_w, out_h, bg_for_gpu, m_out_to_face, pip_mode) = match layout {
        PipLayout::FullFrame => (
            bg_w,
            bg_h,
            rgb24_to_f16_array(bg_rgb24, bg_w, bg_h)?,
            m_bg_to_face,
            PipKernelMode::FullOpaque,
        ),
        PipLayout::Circle { diameter } => {
            let d = diameter.get();
            let (cropped_rgb, m_out_to_bg) = crop_head_window_stabilized(
                bg_rgb24,
                bg_w,
                bg_h,
                m_bg_to_256,
                face_bbox,
                anchor_pose,
                stabilize,
                d,
                d,
            );
            let m_out_to_face = compose_affine(m_bg_to_face, m_out_to_bg);
            (
                d,
                d,
                rgb24_to_f16_array(&cropped_rgb, d, d)?,
                m_out_to_face,
                PipKernelMode::Circle {
                    radius: (d as f32) * 0.5 - 1.0,
                },
            )
        }
        PipLayout::RoundedRect {
            width,
            height,
            radius,
        } => {
            let (ow, oh) = (width.get(), height.get());
            let (cropped_rgb, m_out_to_bg) = crop_head_window_stabilized(
                bg_rgb24,
                bg_w,
                bg_h,
                m_bg_to_256,
                face_bbox,
                anchor_pose,
                stabilize,
                ow,
                oh,
            );
            let m_out_to_face = compose_affine(m_bg_to_face, m_out_to_bg);
            (
                ow,
                oh,
                rgb24_to_f16_array(&cropped_rgb, ow, oh)?,
                m_out_to_face,
                PipKernelMode::RoundedRect {
                    corner_radius: radius as f32,
                },
            )
        }
        _ => (
            bg_w,
            bg_h,
            rgb24_to_f16_array(bg_rgb24, bg_w, bg_h)?,
            m_bg_to_face,
            PipKernelMode::FullOpaque,
        ),
    };

    let rgba_arr = warp_affine_jaw_cas_pip_rgba(
        &bg_for_gpu,
        face_rgb_01_f16,
        jaw_mask_f16,
        m_out_to_face.coeffs,
        cas_strength,
        pip_mode,
    )?;
    let _ = (out_w, out_h);
    Ok(rgba_arr)
}

fn rgb24_to_f16_array(rgb24: &[u8], w: u32, h: u32) -> Result<Array> {
    let raw = Array::from_slice(rgb24, &[h as i32, w as i32, 3]);
    let inv = Array::from_f32(1.0_f32 / 255.0_f32).as_dtype(Dtype::Float16)?;
    Ok(raw.as_dtype(Dtype::Float16)?.multiply(&inv)?)
}

/// Crops a generous head-and-shoulders PiP window with optional damped head stabilization
/// (`stabilize` in `0.0..=1.0`).
///
/// When `stabilize > 0`:
/// - Uses the clip's median `anchor_pose.face_span` so PiP zoom never breathes in/out,
/// - Tracks the smoothed nose center tightly so the head stays calmly centered in the circle,
/// - Counter-rotates `stabilize * (frame_roll - anchor_roll)` so excess head tilt is damped while
///   preserving `(1 - stabilize)` of subtle natural motion.
#[allow(clippy::too_many_arguments)]
fn crop_head_window_stabilized(
    bg_rgb24: &[u8],
    bg_w: u32,
    bg_h: u32,
    m_bg_to_256: AffineMatrix2x3,
    bbox: [f32; 4],
    anchor: AnchorPose,
    stabilize: f32,
    out_w: u32,
    out_h: u32,
) -> (Vec<u8>, AffineMatrix2x3) {
    let stab = stabilize.clamp(0.0, 1.0);
    let aspect = (out_w as f32) / (out_h.max(1) as f32);

    if stab <= 1e-4 {
        // Default desktop fixed-camera mode: lock ONE static crop window across the entire clip
        // using `anchor` (median face center + median span) so the background never pans, tilts,
        // or zooms while the speaker's natural subtle head micro-motion stays authentic.
        let cx = anchor.center[0];
        let cy = anchor.center[1] + 0.04 * anchor.face_span;

        let base_h = (anchor.face_span * 2.25)
            .min(bg_h as f32)
            .min((bg_w as f32) / aspect);
        let crop_h = (base_h.round() as u32).clamp(16, bg_h);
        let crop_w = ((base_h * aspect).round() as u32).clamp(16, bg_w);

        let x0 = (cx - 0.5 * (crop_w as f32))
            .round()
            .clamp(0.0, (bg_w - crop_w) as f32) as u32;
        let y0 = (cy - 0.5 * (crop_h as f32))
            .round()
            .clamp(0.0, (bg_h - crop_h) as f32) as u32;

        let mut sub = vec![0_u8; (crop_w as usize) * (crop_h as usize) * 3];
        let src_stride = (bg_w as usize) * 3;
        let dst_stride = (crop_w as usize) * 3;
        for row in 0..(crop_h as usize) {
            let s_off = ((y0 as usize) + row) * src_stride + (x0 as usize) * 3;
            let d_off = row * dst_stride;
            sub[d_off..d_off + dst_stride].copy_from_slice(&bg_rgb24[s_off..s_off + dst_stride]);
        }

        let resized = resize_rgb_bilinear(&sub, crop_w, crop_h, out_w, out_h);
        let sx = (crop_w as f32) / (out_w.max(1) as f32);
        let sy = (crop_h as f32) / (out_h.max(1) as f32);
        let m_out_to_bg = AffineMatrix2x3 {
            coeffs: [sx, 0.0, x0 as f32, 0.0, sy, y0 as f32],
        };
        return (resized, m_out_to_bg);
    }

    // Stabilized head-locked PiP crop with damped roll counter-rotation.
    let frame_nose = m_bg_to_256
        .invert()
        .map(|inv| apply_affine(inv, [128.0, 128.0]))
        .unwrap_or([0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3])]);
    let frame_roll = -m_bg_to_256.coeffs[3].atan2(m_bg_to_256.coeffs[0]);
    // Cancel `stab` fraction of head tilt relative to horizontal (keep subtle natural micro-tilt).
    let cancel_angle = stab * frame_roll;

    let base_h = (anchor.face_span * 2.25)
        .min((bg_h as f32) * 0.96)
        .min((bg_w as f32) * 0.96 / aspect);
    let scale_out_to_bg = base_h / (out_h.max(1) as f32);

    // Place nose slightly above vertical center (47%) so hair + shoulders sit naturally in circle.
    let out_cx = 0.5 * (out_w as f32);
    let out_cy = 0.47 * (out_h as f32);
    let bg_cx = frame_nose[0].clamp(0.5 * base_h * aspect, (bg_w as f32) - 0.5 * base_h * aspect);
    let bg_cy = frame_nose[1].clamp(0.5 * base_h, (bg_h as f32) - 0.5 * base_h);

    // Map output (ox, oy) -> background (bx, by):
    //   p_bg = R(cancel_angle) * (scale * (p_out - out_c)) + bg_c
    let cos_a = cancel_angle.cos() * scale_out_to_bg;
    let sin_a = cancel_angle.sin() * scale_out_to_bg;
    let tx = bg_cx - (cos_a * out_cx - sin_a * out_cy);
    let ty = bg_cy - (sin_a * out_cx + cos_a * out_cy);
    let m_out_to_bg = AffineMatrix2x3 {
        coeffs: [cos_a, -sin_a, tx, sin_a, cos_a, ty],
    };

    let m_bg_to_out = m_out_to_bg.invert().unwrap_or(AffineMatrix2x3::identity());
    let warped = warp_affine_rgb_bilinear(bg_rgb24, bg_w, bg_h, m_bg_to_out, out_w, out_h);
    (warped, m_out_to_bg)
}
