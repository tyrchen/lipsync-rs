//! Single-pass GPU Metal kernel fusing inverse-affine face paste-back, feathered jawline
//! blending, luma-only CAS sharpening, and circular/rounded-rect RGBA PiP alpha masking.

use std::cell::RefCell;

use mlx_rs::{
    Array, Dtype,
    fast::{MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput},
};

use crate::error::{KernelError, Result};

const WARP_BLEND_SRC: &str = include_str!("../metal/warp_affine_jaw_cas_pip.metal");

thread_local! {
    static WARP_BLEND_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
}

/// Alpha-mask framing mode executed inside [`warp_affine_jaw_cas_pip_rgba`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PipKernelMode {
    /// Full opaque frame (`alpha = 255` everywhere).
    FullOpaque,
    /// Circular PiP mask centered in the output frame with anti-aliased `radius` in pixels.
    Circle {
        /// Circle radius in pixels.
        radius: f32,
    },
    /// Rounded-rectangle PiP mask with anti-aliased `corner_radius` in pixels.
    RoundedRect {
        /// Corner radius in pixels.
        corner_radius: f32,
    },
}

/// Runs the fused GPU warp-affine + jaw-mask blend + luma CAS + RGBA PiP kernel.
///
/// - `bg_rgb`: `[H, W, 3]` FP16 background RGB normalized to `[0.0, 1.0]`.
/// - `face_rgb`: `[FH, FW, 3]` FP16 generated face RGB normalized to `[0.0, 1.0]`.
/// - `jaw_mask`: `[FH, FW]` FP16 feathered lower-face mask in `[0.0, 1.0]`.
/// - `inv_affine`: 2x3 row-major matrix mapping output `(x, y)` to face `(u, v)`.
/// - `cas_strength`: luma CAS gain (`0.0` disables sharpening; `0.7` recommended for MuseTalk).
/// - Returns `[H, W, 4]` `Uint8` RGBA image ready for direct VideoToolbox/AVFoundation encoding.
///
/// # Errors
///
/// Returns [`KernelError::InvalidArgs`] on mismatched shapes/dtypes or [`KernelError::Mlx`] on GPU
/// failure.
pub fn warp_affine_jaw_cas_pip_rgba(
    bg_rgb: &Array,
    face_rgb: &Array,
    jaw_mask: &Array,
    inv_affine: [f32; 6],
    cas_strength: f32,
    pip_mode: PipKernelMode,
) -> Result<Array> {
    const NAME: &str = "warp_affine_jaw_cas_pip";
    let bg_s = bg_rgb.shape();
    let f_s = face_rgb.shape();
    let m_s = jaw_mask.shape();
    if bg_s.len() != 3 || bg_s[2] != 3 || f_s.len() != 3 || f_s[2] != 3 || m_s.len() != 2 {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!(
                "expected bg [H,W,3], face [FH,FW,3], mask [FH,FW]; got {bg_s:?}, {f_s:?}, {m_s:?}"
            ),
        });
    }
    if m_s[0] != f_s[0] || m_s[1] != f_s[1] {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!("jaw_mask {m_s:?} must match face spatial dims {f_s:?}"),
        });
    }
    if bg_rgb.dtype() != Dtype::Float16
        || face_rgb.dtype() != Dtype::Float16
        || jaw_mask.dtype() != Dtype::Float16
    {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: "bg_rgb, face_rgb, and jaw_mask must all be Float16".to_owned(),
        });
    }

    let (mode_id, radius) = match pip_mode {
        PipKernelMode::FullOpaque => (0.0_f32, 0.0_f32),
        PipKernelMode::Circle { radius } => (1.0_f32, radius),
        PipKernelMode::RoundedRect { corner_radius } => (2.0_f32, corner_radius),
    };
    let params_vec = [
        inv_affine[0],
        inv_affine[1],
        inv_affine[2],
        inv_affine[3],
        inv_affine[4],
        inv_affine[5],
        cas_strength,
        mode_id,
        radius,
        0.0_f32,
    ];
    let params = Array::from_slice(&params_vec, &[10]);

    let h = bg_s[0];
    let w = bg_s[1];
    let out_shape = [h, w, 4];

    WARP_BLEND_KERNEL.with(|cell| {
        let mut guard = cell.borrow_mut();
        if guard.is_none() {
            let kernel = MetalKernel::new(
                NAME,
                &["bg", "face", "mask", "params"],
                &["out"],
                WARP_BLEND_SRC,
                MetalKernelOptions {
                    header: String::new(),
                    ensure_row_contiguous: true,
                    atomic_outputs: false,
                },
            )
            .map_err(|source| KernelError::Mlx {
                kernel: NAME,
                source,
            })?;
            *guard = Some(kernel);
        }
        let Some(ref kernel) = *guard else {
            return Err(KernelError::InvalidArgs {
                kernel: NAME,
                reason: "kernel cache uninitialized".to_owned(),
            });
        };

        let outputs = [MetalKernelOutput {
            shape: out_shape.to_vec(),
            dtype: Dtype::Uint8,
        }];
        let options = MetalKernelApplyOptions::default();

        // SAFETY: All 4 input tensors have validated shapes/dtypes and `ensure_row_contiguous =
        // true`.
        #[allow(unsafe_code)]
        let mut res = unsafe {
            kernel.apply(
                &[bg_rgb, face_rgb, jaw_mask, &params],
                &outputs,
                (w, h, 1),
                (16, 16, 1),
                options,
            )
        }
        .map_err(|source| KernelError::Mlx {
            kernel: NAME,
            source,
        })?;
        res.pop().ok_or_else(|| KernelError::InvalidArgs {
            kernel: NAME,
            reason: "kernel returned empty output list".to_owned(),
        })
    })
}

#[cfg(test)]
mod tests {
    use half::f16;
    use mlx_rs::Array;

    use super::*;

    #[test]
    fn test_should_produce_circular_pip_alpha_and_blend_face() {
        let h = 64_usize;
        let w = 64_usize;
        let bg = Array::from_slice(&vec![f16::from_f32(0.2); h * w * 3], &[64, 64, 3]);
        let face = Array::from_slice(&vec![f16::from_f32(0.8); h * w * 3], &[64, 64, 3]);
        let mask = Array::from_slice(&vec![f16::from_f32(1.0); h * w], &[64, 64]);
        let out = warp_affine_jaw_cas_pip_rgba(
            &bg,
            &face,
            &mask,
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            0.0,
            PipKernelMode::Circle { radius: 28.0 },
        )
        .unwrap();
        out.eval().unwrap();
        assert_eq!(out.shape(), &[64, 64, 4]);
        let px = out.as_slice::<u8>();
        // Corner (0,0) must be transparent (alpha == 0)
        assert_eq!(px[3], 0);
        // Center (32,32) must be opaque and blended to face brightness (~204)
        let center_off = (32 * 64 + 32) * 4;
        assert_eq!(px[center_off + 3], 255);
        assert!((i32::from(px[center_off]) - 204).abs() <= 2);
    }
}
