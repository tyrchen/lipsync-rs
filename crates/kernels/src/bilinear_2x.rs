//! Single-pass 2x bilinear upsample and 0.5x bilinear downsample Metal kernels for NHWC
//! `[B, H, W, C]` tensors (`align_corners = false`).
//!
//! Eliminates ~14 intermediate MLX elementwise/concat/stack allocations per upsample call inside
//! `GfpganMlxEnhancer` (29 upsamples per batch) and 2x mask upscaling.

use std::cell::RefCell;

use mlx_rs::{
    Array, Dtype,
    fast::{
        MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
    },
};

use crate::error::{KernelError, Result};

const UPSAMPLE_2X_SRC: &str = include_str!("../metal/bilinear_upsample_2x_nhwc.metal");
const DOWNSAMPLE_2X_SRC: &str = include_str!("../metal/bilinear_downsample_2x_nhwc.metal");

thread_local! {
    static UPSAMPLE_2X_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    static DOWNSAMPLE_2X_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
}

/// Exact single-pass 2x bilinear upsample (`align_corners = false`, 0.75/0.25 edge weights)
/// for 4-D NHWC `[B, H, W, C]` tensors (`f16`, `bf16`, or `f32`).
///
/// # Errors
///
/// Returns [`KernelError::InvalidArgs`] if `x` is not a positive 4-D NHWC float tensor.
pub fn bilinear_upsample_2x_nhwc(x: &Array) -> Result<Array> {
    const NAME: &str = "bilinear_upsample_2x_nhwc";
    let shape = x.shape();
    if shape.len() != 4 || shape.iter().any(|&d| d <= 0) {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!("expected positive 4-D NHWC tensor, got {shape:?}"),
        });
    }
    let dtype = x.dtype();
    if !matches!(dtype, Dtype::Float16 | Dtype::Bfloat16 | Dtype::Float32) {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!("unsupported dtype {dtype:?}; expected f16/bf16/f32"),
        });
    }

    let (b, h, w, c) = (shape[0], shape[1], shape[2], shape[3]);
    let out_h = h * 2;
    let out_w = w * 2;
    let out_wc = out_w * c;
    let tg_x = out_wc.min(256);

    UPSAMPLE_2X_KERNEL.with(|cell| {
        let mut guard = cell.borrow_mut();
        if guard.is_none() {
            let kernel = MetalKernel::new(
                NAME,
                &["x"],
                &["out"],
                UPSAMPLE_2X_SRC,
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
            shape: vec![b, out_h, out_w, c],
            dtype,
        }];
        let options = MetalKernelApplyOptions {
            template_args: vec![("T".to_owned(), TemplateArg::Dtype(dtype))],
            init_value: None,
            verbose: false,
        };

        // SAFETY: `x` is a verified positive 4-D NHWC float tensor and
        // `ensure_row_contiguous = true`.
        #[allow(unsafe_code)]
        let mut res =
            unsafe { kernel.apply(&[x], &outputs, (out_wc, out_h, b), (tg_x, 1, 1), options) }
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

/// Exact single-pass 0.5x bilinear downsample (2x2 box average) for even-sized 4-D NHWC
/// `[B, H, W, C]` tensors (`f16`, `bf16`, or `f32`).
///
/// # Errors
///
/// Returns [`KernelError::InvalidArgs`] if `x` is not a positive 4-D NHWC float tensor with even
/// spatial dimensions `H` and `W`.
pub fn bilinear_downsample_2x_nhwc(x: &Array) -> Result<Array> {
    const NAME: &str = "bilinear_downsample_2x_nhwc";
    let shape = x.shape();
    if shape.len() != 4 || shape.iter().any(|&d| d <= 0) || shape[1] % 2 != 0 || shape[2] % 2 != 0 {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!("expected positive 4-D NHWC tensor with even H/W, got {shape:?}"),
        });
    }
    let dtype = x.dtype();
    if !matches!(dtype, Dtype::Float16 | Dtype::Bfloat16 | Dtype::Float32) {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!("unsupported dtype {dtype:?}; expected f16/bf16/f32"),
        });
    }

    let (b, h, w, c) = (shape[0], shape[1], shape[2], shape[3]);
    let out_h = h / 2;
    let out_w = w / 2;
    let out_wc = out_w * c;
    let tg_x = out_wc.min(256);

    DOWNSAMPLE_2X_KERNEL.with(|cell| {
        let mut guard = cell.borrow_mut();
        if guard.is_none() {
            let kernel = MetalKernel::new(
                NAME,
                &["x"],
                &["out"],
                DOWNSAMPLE_2X_SRC,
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
            shape: vec![b, out_h, out_w, c],
            dtype,
        }];
        let options = MetalKernelApplyOptions {
            template_args: vec![("T".to_owned(), TemplateArg::Dtype(dtype))],
            init_value: None,
            verbose: false,
        };

        // SAFETY: `x` is a verified even-H/W 4-D NHWC float tensor and
        // `ensure_row_contiguous = true`.
        #[allow(unsafe_code)]
        let mut res =
            unsafe { kernel.apply(&[x], &outputs, (out_wc, out_h, b), (tg_x, 1, 1), options) }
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
    use mlx_rs::Array;

    use super::*;

    #[test]
    fn test_bilinear_upsample_2x_matches_pytorch_align_corners_false() {
        // 1x2x2x1: [[0, 4], [8, 12]]
        let input = Array::from_slice(&[0.0_f32, 4.0, 8.0, 12.0], &[1, 2, 2, 1]);
        let out = bilinear_upsample_2x_nhwc(&input).expect("upsample should succeed");
        out.eval().expect("eval should succeed");
        assert_eq!(out.shape(), &[1, 4, 4, 1]);
        let v = out.as_slice::<f32>();
        // Row 0 (y=0 clamped -> 0, 1, 3, 4)
        // Row 1 (0.75*row0 + 0.25*row1 -> 2, 3, 5, 6)
        // Row 2 (0.25*row0 + 0.75*row1 -> 6, 7, 9, 10)
        // Row 3 (row1 clamped -> 8, 9, 11, 12)
        let expected = [
            0.0_f32, 1.0, 3.0, 4.0, 2.0, 3.0, 5.0, 6.0, 6.0, 7.0, 9.0, 10.0, 8.0, 9.0, 11.0, 12.0,
        ];
        for (a, b) in v.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-5, "got {a}, expected {b}");
        }
    }

    #[test]
    fn test_bilinear_downsample_2x_exact_box_avg() {
        let input = Array::from_slice(
            &[
                0.0_f32, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0, 26.0,
                28.0, 30.0,
            ],
            &[1, 4, 4, 1],
        );
        let out = bilinear_downsample_2x_nhwc(&input).expect("downsample should succeed");
        out.eval().expect("eval should succeed");
        assert_eq!(out.shape(), &[1, 2, 2, 1]);
        let v = out.as_slice::<f32>();
        assert_eq!(v, &[5.0, 9.0, 21.0, 25.0]);
    }
}
