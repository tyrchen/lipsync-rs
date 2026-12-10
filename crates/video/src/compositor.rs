//! Single-pass GPU Metal compositor fusing inverse-affine face paste-back, feathered jawline
//! blending, luma CAS detail boost, and circular/rounded-rect RGBA PiP framing.

use half::f16;
use lipsync_rs_core::{AffineMatrix2x3, PipLayout};
use lipsync_rs_kernels::{PipKernelMode, warp_affine_jaw_cas_pip_rgba};
use mlx_rs::Array;

use crate::{
    error::Result,
    geometry::{compose_affine, resize_rgb_bilinear},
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

/// Composites one generated face (`[FH, FW, 3]` FP16 RGB in `[0, 1]`) onto its background
/// `RGB24` frame using the custom Metal kernel, returning tightly-packed `RGBA8` pixels ready
/// for [`crate::VideoWriter::write_rgba_frame`].
///
/// - For [`PipLayout::FullFrame`], blends directly onto the full-resolution source frame.
/// - For [`PipLayout::Circle`] / [`PipLayout::RoundedRect`], crops a centered head-and-shoulders
///   window around `face_bbox`, updates the affine matrix analytically so the GPU kernel samples
///   directly at output resolution with zero double-resampling of the generated face, and emits an
///   anti-aliased alpha channel.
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
    face_bbox: [f32; 4],
    cas_strength: f32,
    layout: PipLayout,
) -> Result<Vec<u8>> {
    let (out_w, out_h, bg_for_gpu, m_out_to_face, pip_mode) = match layout {
        PipLayout::FullFrame => (
            bg_w,
            bg_h,
            rgb24_to_f16_array(bg_rgb24, bg_w, bg_h),
            m_bg_to_face,
            PipKernelMode::FullOpaque,
        ),
        PipLayout::Circle { diameter } => {
            let d = diameter.get();
            let (cropped_rgb, m_out_to_bg) =
                crop_head_window(bg_rgb24, bg_w, bg_h, face_bbox, d, d);
            let m_out_to_face = compose_affine(m_bg_to_face, m_out_to_bg);
            (
                d,
                d,
                rgb24_to_f16_array(&cropped_rgb, d, d),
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
            let (cropped_rgb, m_out_to_bg) =
                crop_head_window(bg_rgb24, bg_w, bg_h, face_bbox, ow, oh);
            let m_out_to_face = compose_affine(m_bg_to_face, m_out_to_bg);
            (
                ow,
                oh,
                rgb24_to_f16_array(&cropped_rgb, ow, oh),
                m_out_to_face,
                PipKernelMode::RoundedRect {
                    corner_radius: radius as f32,
                },
            )
        }
        _ => (
            bg_w,
            bg_h,
            rgb24_to_f16_array(bg_rgb24, bg_w, bg_h),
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
    rgba_arr.eval()?;

    let _ = (out_w, out_h);
    Ok(rgba_arr.as_slice::<u8>().to_vec())
}

fn rgb24_to_f16_array(rgb24: &[u8], w: u32, h: u32) -> Array {
    let inv = 1.0_f32 / 255.0_f32;
    let f16s: Vec<f16> = rgb24
        .iter()
        .map(|&v| f16::from_f32(f32::from(v) * inv))
        .collect();
    Array::from_slice(&f16s, &[h as i32, w as i32, 3])
}

/// Crops a generous head-and-shoulders window centered on `face_bbox`, resizes it to
/// `(out_w, out_h)`, and returns `(resized_rgb24, m_out_to_bg)` mapping output `(ox, oy)` back
/// into original background coordinates `(bx, by)`.
fn crop_head_window(
    bg_rgb24: &[u8],
    bg_w: u32,
    bg_h: u32,
    bbox: [f32; 4],
    out_w: u32,
    out_h: u32,
) -> (Vec<u8>, AffineMatrix2x3) {
    let bw = (bbox[2] - bbox[0]).max(32.0);
    let bh = (bbox[3] - bbox[1]).max(32.0);
    let cx = 0.5 * (bbox[0] + bbox[2]);
    // Shift center slightly downward so hair + chin + upper shoulders sit comfortably inside PiP.
    let cy = 0.5 * (bbox[1] + bbox[3]) + 0.06 * bh;

    let aspect = (out_w as f32) / (out_h.max(1) as f32);
    let base_h = (bw.max(bh) * 2.15)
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
    (resized, m_out_to_bg)
}
