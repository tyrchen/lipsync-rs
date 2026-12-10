//! Fused 32-group NHWC `GroupNorm` and `GroupNorm + SiLU` Metal kernel (`2.1x-2.2x` faster
//! than eager MLX ops on Apple M5 Pro, `clade:RES-176` §4.5).

use std::cell::RefCell;

use mlx_rs::{
    Array, Dtype,
    fast::{
        MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
    },
};

use crate::error::{KernelError, Result};

const GN32_SRC: &str = include_str!("../metal/fused_gn32_nhwc.metal");

thread_local! {
    static GN32_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
}

/// Numerical stability epsilon variant matching SD 1.5 U-Net (`1e-5`) and VAE/Transformer (`1e-6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroupNormEps {
    /// `1e-5` (SD 1.5 U-Net ResNet blocks and `conv_norm_out`).
    E1e5,
    /// `1e-6` (SD 1.5 `sd-vae-ft-mse` and `Transformer2D/3DModel` group norm).
    E1e6,
}

/// Applies fused 32-group `GroupNorm` in NHWC layout (`[N, H, W, C]`).
///
/// # Errors
///
/// Returns [`KernelError::InvalidArgs`] if `x` is not 4-D NHWC with `C % 32 == 0` or if
/// `weight`/`bias` lengths do not equal `C`.
pub fn fused_group_norm_32_nhwc(
    x: &Array,
    weight: &Array,
    bias: &Array,
    eps: GroupNormEps,
) -> Result<Array> {
    dispatch_gn32(x, weight, bias, eps, false)
}

/// Applies fused 32-group `GroupNorm + SiLU` in NHWC layout (`[N, H, W, C]`).
///
/// # Errors
///
/// Returns [`KernelError::InvalidArgs`] if `x` is not 4-D NHWC with `C % 32 == 0` or if
/// `weight`/`bias` lengths do not equal `C`.
pub fn fused_group_norm_32_silu_nhwc(
    x: &Array,
    weight: &Array,
    bias: &Array,
    eps: GroupNormEps,
) -> Result<Array> {
    dispatch_gn32(x, weight, bias, eps, true)
}

fn dispatch_gn32(
    x: &Array,
    weight: &Array,
    bias: &Array,
    eps: GroupNormEps,
    apply_silu: bool,
) -> Result<Array> {
    const NAME: &str = "fused_gn32_nhwc";
    let shape = x.shape();
    if shape.len() != 4 {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!("expected 4-D NHWC tensor, got shape {shape:?}"),
        });
    }
    let n = shape[0];
    let c = shape[3];
    if n <= 0 || shape[1] <= 0 || shape[2] <= 0 || c <= 0 || c % 32 != 0 {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!(
                "invalid NHWC shape {shape:?}; channels must be positive multiple of 32"
            ),
        });
    }
    let c_usize = usize::try_from(c).unwrap_or(0);
    if weight.size() != c_usize || bias.size() != c_usize {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!(
                "weight ({}) and bias ({}) lengths must equal C ({c})",
                weight.size(),
                bias.size()
            ),
        });
    }
    let dtype = x.dtype();
    if !matches!(dtype, Dtype::Float16 | Dtype::Bfloat16 | Dtype::Float32) {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!("unsupported dtype {dtype:?}; expected f16/bf16/f32"),
        });
    }

    let eps_1e6 = matches!(eps, GroupNormEps::E1e6);
    let out_shape = shape.to_vec();

    GN32_KERNEL.with(|cell| {
        let mut guard = cell.borrow_mut();
        if guard.is_none() {
            let kernel = MetalKernel::new(
                NAME,
                &["x", "weight", "bias"],
                &["out"],
                GN32_SRC,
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
            shape: out_shape,
            dtype,
        }];
        let options = MetalKernelApplyOptions {
            template_args: vec![
                ("T".to_owned(), TemplateArg::Dtype(dtype)),
                ("APPLY_SILU".to_owned(), TemplateArg::Bool(apply_silu)),
                ("EPS_1E6".to_owned(), TemplateArg::Bool(eps_1e6)),
            ],
            init_value: None,
            verbose: false,
        };

        // SAFETY: `x`, `weight`, and `bias` have verified 4-D NHWC / C-length bounds and
        // `ensure_row_contiguous = true`; `grid` launches exactly one 256-thread TG per (n, g).
        #[allow(unsafe_code)]
        let mut res = unsafe {
            kernel.apply(
                &[x, weight, bias],
                &outputs,
                (32 * 256, n, 1),
                (256, 1, 1),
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
    use mlx_rs::{Array, Dtype, nn};

    use super::*;

    #[test]
    fn test_should_match_reference_group_norm_silu_within_fp16_tolerance() {
        let shape = [2, 8, 8, 64];
        let n_elems: usize = shape.iter().map(|&d| d as usize).product();
        let data: Vec<f16> = (0..n_elems)
            .map(|i| f16::from_f32(((i % 37) as f32 - 18.0) * 0.1))
            .collect();
        let w: Vec<f16> = (0..64)
            .map(|i| f16::from_f32(0.8 + (i as f32) * 0.005))
            .collect();
        let b: Vec<f16> = (0..64)
            .map(|i| f16::from_f32((i as f32 - 32.0) * 0.003))
            .collect();

        let x = Array::from_slice(&data, &shape);
        let weight = Array::from_slice(&w, &[64]);
        let bias = Array::from_slice(&b, &[64]);

        let y_msl = fused_group_norm_32_silu_nhwc(&x, &weight, &bias, GroupNormEps::E1e5).unwrap();
        y_msl.eval().unwrap();

        // Reference: compute GroupNorm(32) + SiLU in f32
        let x32 = x.as_dtype(Dtype::Float32).unwrap();
        let xg = x32.reshape(&[2, 64, 32, 2]).unwrap();
        let mean = xg.mean_axes(&[1, 3], true).unwrap();
        let diff = xg.subtract(&mean).unwrap();
        let var = diff.square().unwrap().mean_axes(&[1, 3], true).unwrap();
        let norm = diff
            .divide(var.add(Array::from_f32(1e-5)).unwrap().sqrt().unwrap())
            .unwrap()
            .reshape(&shape)
            .unwrap();
        let scaled = norm
            .multiply(weight.as_dtype(Dtype::Float32).unwrap())
            .unwrap()
            .add(bias.as_dtype(Dtype::Float32).unwrap())
            .unwrap();
        let y_ref = nn::silu(&scaled).unwrap();
        y_ref.eval().unwrap();

        let max_err = y_msl
            .as_dtype(Dtype::Float32)
            .unwrap()
            .subtract(&y_ref)
            .unwrap()
            .abs()
            .unwrap()
            .max(false)
            .unwrap();
        max_err.eval().unwrap();
        let err = max_err.item_exact::<f32>();
        assert!(err < 5e-3, "err={err}");
    }
}
