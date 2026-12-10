//! Native Apple Silicon MLX BF16 batched `GFPGANv1.4` (`GFPGANv1Clean`) 512px face enhancer.
//!
//! Runs directly on GPU arrays (`[B, 256, 256, 3]` -> `[B, 512, 512, 3]`) with zero CPU
//! round-trips and zero `CVPixelBuffer` copies:
//! - Uses **BFloat16** weights & activations (full FP32 dynamic range prevents the StyleGAN2 FP16
//!   overflow observed on Apple Neural Engine while keeping 2-byte Metal 4 NAX throughput).
//! - Factors StyleGAN2 `ModulatedConv2d` into `x * style -> batched conv2d -> y * demod` (with FP32
//!   demodulation `rsqrt`), replacing per-sample grouped convs with a single shared-weight batched
//!   Metal 4 NAX convolution across all `B` frames.

use std::{collections::HashMap, path::Path};

use mlx_rs::{
    Array, Dtype,
    ops::{
        broadcast_to, clip, concatenate, conv2d, indexing::IndexOp, maximum, rsqrt, split_equal,
        stack,
    },
};
use tracing::info;

use crate::error::{MuseTalkError, Result};

/// Default GPU micro-batch size for batched 512x512 MLX GFPGAN restoration.
pub const DEFAULT_GFPGAN_BATCH_SIZE: usize = 4;

fn ensure_bf16(x: &Array) -> Result<Array> {
    if x.dtype() == Dtype::Bfloat16 {
        Ok(x.clone())
    } else {
        Ok(x.as_dtype(Dtype::Bfloat16)?)
    }
}

fn lrelu_bf16(x: &Array) -> Result<Array> {
    let slope = Array::from_f32(0.2).as_dtype(Dtype::Bfloat16)?;
    Ok(maximum(x, &x.multiply(&slope)?)?)
}

/// Exact `torch.nn.functional.interpolate(x, scale_factor=0.5, mode="bilinear",
/// align_corners=False)` for even-sized NHWC `[B, H, W, C]` tensors (2x2 box average).
fn bilinear_downsample_2x_nhwc(x: &Array) -> Result<Array> {
    let s = x.shape();
    let (b, h, w, c) = (s[0], s[1], s[2], s[3]);
    Ok(x.reshape(&[b, h / 2, 2, w / 2, 2, c])?
        .mean_axes(&[2, 4], false)?)
}

/// Exact `torch.nn.functional.interpolate(x, scale_factor=2.0, mode="bilinear",
/// align_corners=False)` for NHWC `[B, H, W, C]` tensors via separable 0.75/0.25 edge blends.
fn bilinear_upsample_2x_nhwc(x: &Array) -> Result<Array> {
    let s = x.shape();
    let (b, h, w, c) = (s[0], s[1], s[2], s[3]);
    let w75 = Array::from_f32(0.75).as_dtype(x.dtype())?;
    let w25 = Array::from_f32(0.25).as_dtype(x.dtype())?;

    // Vertical 2x pass
    let first_h = x.index((.., 0..1, .., ..));
    let last_h = x.index((.., h - 1..h, .., ..));
    let prev_h = concatenate(&[&first_h, &x.index((.., ..h - 1, .., ..))], 1)?;
    let next_h = concatenate(&[&x.index((.., 1..h, .., ..)), &last_h], 1)?;
    let even_h = x.multiply(&w75)?.add(&prev_h.multiply(&w25)?)?;
    let odd_h = x.multiply(&w75)?.add(&next_h.multiply(&w25)?)?;
    let v = stack(&[&even_h, &odd_h], 2)?.reshape(&[b, h * 2, w, c])?;

    // Horizontal 2x pass
    let first_w = v.index((.., .., 0..1, ..));
    let last_w = v.index((.., .., w - 1..w, ..));
    let prev_w = concatenate(&[&first_w, &v.index((.., .., ..w - 1, ..))], 2)?;
    let next_w = concatenate(&[&v.index((.., .., 1..w, ..)), &last_w], 2)?;
    let even_w = v.multiply(&w75)?.add(&prev_w.multiply(&w25)?)?;
    let odd_w = v.multiply(&w75)?.add(&next_w.multiply(&w25)?)?;
    Ok(stack(&[&even_w, &odd_w], 3)?.reshape(&[b, h * 2, w * 2, c])?)
}

fn take_tensor(weights: &mut HashMap<String, Array>, key: &str) -> Result<Array> {
    weights
        .remove(key)
        .ok_or_else(|| MuseTalkError::MissingWeight {
            key: key.to_owned(),
        })
}

#[derive(Debug)]
struct Conv2dLayer {
    weight: Array,
    bias: Option<Array>,
    pad: i32,
}

impl Conv2dLayer {
    fn take(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        has_bias: bool,
        pad: i32,
    ) -> Result<Self> {
        let weight = ensure_bf16(&take_tensor(weights, &format!("{prefix}.weight"))?)?;
        let bias = if has_bias {
            Some(ensure_bf16(&take_tensor(
                weights,
                &format!("{prefix}.bias"),
            )?)?)
        } else {
            None
        };
        Ok(Self { weight, bias, pad })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let y = conv2d(x, &self.weight, (1, 1), (self.pad, self.pad), (1, 1), 1)?;
        match &self.bias {
            Some(b) => Ok(y.add(b)?),
            None => Ok(y),
        }
    }
}

#[derive(Debug)]
struct LinearLayer {
    weight_t: Array,
    bias: Array,
}

impl LinearLayer {
    fn take(weights: &mut HashMap<String, Array>, prefix: &str) -> Result<Self> {
        let weight = ensure_bf16(&take_tensor(weights, &format!("{prefix}.weight"))?)?;
        let bias = ensure_bf16(&take_tensor(weights, &format!("{prefix}.bias"))?)?;
        Ok(Self {
            weight_t: weight.t(),
            bias,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        Ok(x.matmul(&self.weight_t)?.add(&self.bias)?)
    }
}

#[derive(Debug)]
struct ResBlockClean {
    conv1: Conv2dLayer,
    conv2: Conv2dLayer,
    skip: Conv2dLayer,
    is_up: bool,
}

impl ResBlockClean {
    fn take(weights: &mut HashMap<String, Array>, prefix: &str, is_up: bool) -> Result<Self> {
        Ok(Self {
            conv1: Conv2dLayer::take(weights, &format!("{prefix}.conv1"), true, 1)?,
            conv2: Conv2dLayer::take(weights, &format!("{prefix}.conv2"), true, 1)?,
            skip: Conv2dLayer::take(weights, &format!("{prefix}.skip"), false, 0)?,
            is_up,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let h = lrelu_bf16(&self.conv1.forward(x)?)?;
        let (h, s) = if self.is_up {
            (
                bilinear_upsample_2x_nhwc(&h)?,
                bilinear_upsample_2x_nhwc(x)?,
            )
        } else {
            (
                bilinear_downsample_2x_nhwc(&h)?,
                bilinear_downsample_2x_nhwc(x)?,
            )
        };
        let h = lrelu_bf16(&self.conv2.forward(&h)?)?;
        let s = self.skip.forward(&s)?;
        Ok(h.add(&s)?)
    }
}

#[derive(Debug)]
struct ConditionBranch {
    conv0: Conv2dLayer,
    conv2: Conv2dLayer,
}

impl ConditionBranch {
    fn take(weights: &mut HashMap<String, Array>, prefix: &str) -> Result<Self> {
        Ok(Self {
            conv0: Conv2dLayer::take(weights, &format!("{prefix}.0"), true, 1)?,
            conv2: Conv2dLayer::take(weights, &format!("{prefix}.2"), true, 1)?,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let h = lrelu_bf16(&self.conv0.forward(x)?)?;
        self.conv2.forward(&h)
    }
}

#[derive(Debug)]
struct ModulatedConv2d {
    modulation: LinearLayer,
    weight: Array,
    /// Precomputed `[C_in, C_out]` FP32 spatial L2 weight norm (`sum_{kh,kw} w^2`)^T for exact
    /// factored demodulation without grouped-convolution overhead.
    w_sq_t: Option<Array>,
    pad: i32,
    upsample: bool,
    c_in: i32,
    c_out: i32,
}

impl ModulatedConv2d {
    fn take(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        demodulate: bool,
        upsample: bool,
        pad: i32,
    ) -> Result<Self> {
        let modulation = LinearLayer::take(weights, &format!("{prefix}.modulation"))?;
        let weight = ensure_bf16(&take_tensor(weights, &format!("{prefix}.weight"))?)?;
        let ws = weight.shape();
        let (c_out, c_in) = (ws[0], ws[3]);
        let w_sq_t = if demodulate {
            let w32 = weight.as_dtype(Dtype::Float32)?;
            // [C_out, K, K, C_in] -> sum over (K, K) -> [C_out, C_in] -> transpose -> [C_in, C_out]
            let w_sq = w32.square()?.sum_axes(&[1, 2], false)?.t();
            w_sq.eval()?;
            Some(w_sq)
        } else {
            None
        };
        Ok(Self {
            modulation,
            weight,
            w_sq_t,
            pad,
            upsample,
            c_in,
            c_out,
        })
    }

    fn forward(&self, x: &Array, style: &Array) -> Result<Array> {
        let b = x.shape()[0];
        let s = self.modulation.forward(style)?; // [B, C_in] BF16
        let x_in = if self.upsample {
            bilinear_upsample_2x_nhwc(x)?
        } else {
            x.clone()
        };
        let x_mod = x_in.multiply(&s.reshape(&[b, 1, 1, self.c_in])?)?;
        let y = conv2d(
            &x_mod,
            &self.weight,
            (1, 1),
            (self.pad, self.pad),
            (1, 1),
            1,
        )?;
        if let Some(w_sq_t) = &self.w_sq_t {
            let s32 = s.as_dtype(Dtype::Float32)?;
            let denom = s32.square()?.matmul(w_sq_t)?.add(Array::from_f32(1e-8))?;
            let dem = rsqrt(&denom)?
                .as_dtype(Dtype::Bfloat16)?
                .reshape(&[b, 1, 1, self.c_out])?;
            Ok(y.multiply(&dem)?)
        } else {
            Ok(y)
        }
    }
}

#[derive(Debug)]
struct StyleConv {
    modulated_conv: ModulatedConv2d,
    noise_weight: Array,
    noise: Array,
    bias: Array,
}

impl StyleConv {
    fn take(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        noise_idx: usize,
        upsample: bool,
    ) -> Result<Self> {
        let modulated_conv = ModulatedConv2d::take(
            weights,
            &format!("{prefix}.modulated_conv"),
            true,
            upsample,
            1,
        )?;
        let noise_weight = ensure_bf16(&take_tensor(weights, &format!("{prefix}.weight"))?)?;
        let noise = ensure_bf16(&take_tensor(
            weights,
            &format!("stylegan_decoder.noises.noise{noise_idx}"),
        )?)?;
        let bias = ensure_bf16(&take_tensor(weights, &format!("{prefix}.bias"))?)?;
        Ok(Self {
            modulated_conv,
            noise_weight,
            noise,
            bias,
        })
    }

    fn forward(&self, x: &Array, style: &Array) -> Result<Array> {
        let sqrt2 = Array::from_f32(std::f32::consts::SQRT_2).as_dtype(Dtype::Bfloat16)?;
        let y = self.modulated_conv.forward(x, style)?.multiply(&sqrt2)?;
        let y = y
            .add(&self.noise_weight.multiply(&self.noise)?)?
            .add(&self.bias)?;
        lrelu_bf16(&y)
    }
}

#[derive(Debug)]
struct ToRgb {
    modulated_conv: ModulatedConv2d,
    bias: Array,
    upsample_skip: bool,
}

impl ToRgb {
    fn take(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        upsample_skip: bool,
    ) -> Result<Self> {
        let modulated_conv = ModulatedConv2d::take(
            weights,
            &format!("{prefix}.modulated_conv"),
            false,
            false,
            0,
        )?;
        let bias = ensure_bf16(&take_tensor(weights, &format!("{prefix}.bias"))?)?;
        Ok(Self {
            modulated_conv,
            bias,
            upsample_skip,
        })
    }

    fn forward(&self, x: &Array, style: &Array, skip: Option<&Array>) -> Result<Array> {
        let y = self.modulated_conv.forward(x, style)?.add(&self.bias)?;
        match skip {
            Some(sk) => {
                let sk_up = if self.upsample_skip {
                    bilinear_upsample_2x_nhwc(sk)?
                } else {
                    sk.clone()
                };
                Ok(y.add(&sk_up)?)
            }
            None => Ok(y),
        }
    }
}

/// Pure-Rust Apple Silicon MLX BF16 batched `GFPGANv1.4` 512px face enhancer.
#[derive(Debug)]
pub struct GfpganMlxEnhancer {
    conv_body_first: Conv2dLayer,
    conv_body_down: Vec<ResBlockClean>,
    final_conv: Conv2dLayer,
    final_linear: LinearLayer,
    conv_body_up: Vec<ResBlockClean>,
    condition_scale: Vec<ConditionBranch>,
    condition_shift: Vec<ConditionBranch>,
    constant_input: Array,
    style_conv1: StyleConv,
    to_rgb1: ToRgb,
    style_convs: Vec<StyleConv>,
    to_rgbs: Vec<ToRgb>,
}

impl GfpganMlxEnhancer {
    /// Loads a pre-converted NHWC BF16 `gfpgan_v1.4_mlx.safetensors` file onto the MLX GPU.
    ///
    /// # Errors
    ///
    /// Returns [`MuseTalkError::InvalidInput`] or [`MuseTalkError::MissingWeight`] if loading
    /// fails.
    pub fn from_safetensors(path: &Path) -> Result<Self> {
        let mut weights =
            Array::load_safetensors(path).map_err(|e| MuseTalkError::InvalidInput {
                reason: format!(
                    "failed to load GFPGAN MLX safetensors `{}`: {e}",
                    path.display()
                ),
            })?;
        let tensor_count = weights.len();

        let conv_body_first = Conv2dLayer::take(&mut weights, "conv_body_first", true, 0)?;
        let mut conv_body_down = Vec::with_capacity(7);
        for i in 0..7 {
            conv_body_down.push(ResBlockClean::take(
                &mut weights,
                &format!("conv_body_down.{i}"),
                false,
            )?);
        }
        let final_conv = Conv2dLayer::take(&mut weights, "final_conv", true, 1)?;
        let final_linear = LinearLayer::take(&mut weights, "final_linear")?;

        let mut conv_body_up = Vec::with_capacity(7);
        let mut condition_scale = Vec::with_capacity(7);
        let mut condition_shift = Vec::with_capacity(7);
        for i in 0..7 {
            conv_body_up.push(ResBlockClean::take(
                &mut weights,
                &format!("conv_body_up.{i}"),
                true,
            )?);
            condition_scale.push(ConditionBranch::take(
                &mut weights,
                &format!("condition_scale.{i}"),
            )?);
            condition_shift.push(ConditionBranch::take(
                &mut weights,
                &format!("condition_shift.{i}"),
            )?);
        }

        let constant_input = ensure_bf16(&take_tensor(
            &mut weights,
            "stylegan_decoder.constant_input.weight",
        )?)?;
        let style_conv1 = StyleConv::take(&mut weights, "stylegan_decoder.style_conv1", 0, false)?;
        let to_rgb1 = ToRgb::take(&mut weights, "stylegan_decoder.to_rgb1", false)?;

        let mut style_convs = Vec::with_capacity(14);
        let mut to_rgbs = Vec::with_capacity(7);
        for i in 0..7 {
            style_convs.push(StyleConv::take(
                &mut weights,
                &format!("stylegan_decoder.style_convs.{}", 2 * i),
                2 * i + 1,
                true,
            )?);
            style_convs.push(StyleConv::take(
                &mut weights,
                &format!("stylegan_decoder.style_convs.{}", 2 * i + 1),
                2 * i + 2,
                false,
            )?);
            to_rgbs.push(ToRgb::take(
                &mut weights,
                &format!("stylegan_decoder.to_rgbs.{i}"),
                true,
            )?);
        }

        info!(
            tensors = tensor_count,
            path = %path.display(),
            "loaded native MLX BF16 GFPGANv1.4 512px face enhancer"
        );

        Ok(Self {
            conv_body_first,
            conv_body_down,
            final_conv,
            final_linear,
            conv_body_up,
            condition_scale,
            condition_shift,
            constant_input,
            style_conv1,
            to_rgb1,
            style_convs,
            to_rgbs,
        })
    }

    /// Runs raw `GFPGANv1Clean` restoration on a `[B, 512, 512, 3]` BF16 tensor in `[-1, 1]`,
    /// returning `[B, 512, 512, 3]` BF16 in approximately `[-1, 1]`.
    fn forward_512_bf16(&self, x_neg1_1: &Array) -> Result<Array> {
        let b = x_neg1_1.shape()[0];
        let mut feat = lrelu_bf16(&self.conv_body_first.forward(x_neg1_1)?)?;
        let mut unet_skips = Vec::with_capacity(7);
        for down in &self.conv_body_down {
            feat = down.forward(&feat)?;
            unet_skips.push(feat.clone());
        }
        unet_skips.reverse();
        feat = lrelu_bf16(&self.final_conv.forward(&feat)?)?;

        // Match PyTorch NCHW `feat.view(B, -1)` flattening order (`[B, C, H, W]`).
        let flat = feat.transpose_axes(&[0, 3, 1, 2])?.reshape(&[b, 4096])?;
        let styles = self.final_linear.forward(&flat)?.reshape(&[b, 16, 512])?;

        let mut conditions = Vec::with_capacity(14);
        for i in 0..7 {
            let skipped = feat.add(&unet_skips[i])?;
            feat = self.conv_body_up[i].forward(&skipped)?;
            conditions.push(self.condition_scale[i].forward(&feat)?);
            conditions.push(self.condition_shift[i].forward(&feat)?);
        }

        let mut out = broadcast_to(&self.constant_input, &[b, 4, 4, 512])?;
        let s0 = styles.index((.., 0, ..));
        out = self.style_conv1.forward(&out, &s0)?;
        let s1 = styles.index((.., 1, ..));
        let mut skip = self.to_rgb1.forward(&out, &s1, None)?;

        for i in 0..7 {
            let si = (1 + 2 * i) as i32;
            let st_a = styles.index((.., si, ..));
            out = self.style_convs[2 * i].forward(&out, &st_a)?;

            // SFT-half modulation on the second half of channels.
            let mut halves = split_equal(&out, 2, -1)?;
            let out_same = halves.remove(0);
            let out_sft = halves.remove(0);
            let out_sft = out_sft
                .multiply(&conditions[2 * i])?
                .add(&conditions[2 * i + 1])?;
            out = concatenate(&[&out_same, &out_sft], -1)?;

            let st_b = styles.index((.., si + 1, ..));
            out = self.style_convs[2 * i + 1].forward(&out, &st_b)?;

            let st_rgb = styles.index((.., si + 2, ..));
            skip = self.to_rgbs[i].forward(&out, &st_rgb, Some(&skip))?;
        }

        Ok(skip)
    }

    /// Enhances a batch of `[B, 256, 256, 3]` FP16 RGB faces in `[0.0, 1.0]` directly on GPU
    /// into `[B, 512, 512, 3]` FP16 RGB in `[0.0, 1.0]` blended with bilinear-upscaled input
    /// using `blend` (`0.0..=1.0`), running in GPU micro-batches of `micro_batch` frames.
    ///
    /// # Errors
    ///
    /// Returns [`MuseTalkError::InvalidInput`] on shape mismatch or propagates MLX errors.
    pub fn enhance_batch_256_to_512_f16(
        &self,
        faces_256_01: &Array,
        blend: f32,
        micro_batch: usize,
    ) -> Result<Array> {
        let s = faces_256_01.shape();
        if s.len() != 4 || s[1] != 256 || s[2] != 256 || s[3] != 3 {
            return Err(MuseTalkError::InvalidInput {
                reason: format!("expected [B, 256, 256, 3] faces for GFPGAN, got {s:?}"),
            });
        }
        let n = usize::try_from(s[0]).unwrap_or(0);
        let mb = micro_batch.max(1);
        let k = blend.clamp(0.0, 1.0);

        let two = Array::from_f32(2.0).as_dtype(Dtype::Bfloat16)?;
        let one = Array::from_f32(1.0).as_dtype(Dtype::Bfloat16)?;
        let half = Array::from_f32(0.5).as_dtype(Dtype::Bfloat16)?;
        let zero = Array::from_f32(0.0).as_dtype(Dtype::Bfloat16)?;
        let w_gfp = Array::from_f32(k).as_dtype(Dtype::Bfloat16)?;
        let w_base = Array::from_f32(1.0 - k).as_dtype(Dtype::Bfloat16)?;

        let mut outputs = Vec::new();
        let mut start = 0;
        while start < n {
            let end = (start + mb).min(n);
            let slice = faces_256_01
                .index((start as i32..end as i32, .., .., ..))
                .as_dtype(Dtype::Bfloat16)?;
            let base_512 = bilinear_upsample_2x_nhwc(&slice)?;
            let x_in = base_512.multiply(&two)?.subtract(&one)?;
            let raw_out = self.forward_512_bf16(&x_in)?;
            let gfp_01 = clip(&raw_out.multiply(&half)?.add(&half)?, (&zero, &one))?;
            let blended = if k >= 1.0 - 1e-4 {
                gfp_01
            } else {
                gfp_01.multiply(&w_gfp)?.add(&base_512.multiply(&w_base)?)?
            };
            let out_f16 = blended.as_dtype(Dtype::Float16)?;
            out_f16.eval()?;
            outputs.push(out_f16);
            start = end;
        }

        if outputs.len() == 1 {
            Ok(outputs.remove(0))
        } else {
            let refs: Vec<&Array> = outputs.iter().collect();
            Ok(concatenate(&refs, 0)?)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_bilinear_upsample_and_downsample_roundtrip_constant_field() {
        let data = vec![0.42_f32; 2 * 4 * 4 * 3];
        let x = Array::from_slice(&data, &[2, 4, 4, 3])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let up = bilinear_upsample_2x_nhwc(&x).unwrap();
        up.eval().unwrap();
        assert_eq!(up.shape(), &[2, 8, 8, 3]);
        let dn = bilinear_downsample_2x_nhwc(&up).unwrap();
        dn.eval().unwrap();
        assert_eq!(dn.shape(), &[2, 4, 4, 3]);
        let err = dn
            .as_dtype(Dtype::Float32)
            .unwrap()
            .subtract(x.as_dtype(Dtype::Float32).unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .max(false)
            .unwrap();
        err.eval().unwrap();
        assert!(err.item_exact::<f32>() < 1e-2);
    }

    #[test]
    #[ignore = "requires local gfpgan_v1.4_mlx.safetensors weights"]
    fn test_should_run_gfpgan_mlx_batched_without_overflow() {
        let p = Path::new(
            "/Users/tchen/.gemini/antigravity-cli/brain/2e07334a-f6e3-4fc6-bf23-e7d6b8fe1546/\
             scratch/ab_test/weights/gfpgan-mlx/gfpgan_v1.4_mlx.safetensors",
        );
        let gfp = GfpganMlxEnhancer::from_safetensors(p).unwrap();
        let x = Array::zeros::<f32>(&[2, 256, 256, 3])
            .unwrap()
            .add(Array::from_f32(0.5))
            .unwrap()
            .as_dtype(Dtype::Float16)
            .unwrap();
        let y = gfp.enhance_batch_256_to_512_f16(&x, 0.8, 2).unwrap();
        y.eval().unwrap();
        assert_eq!(y.shape(), &[2, 512, 512, 3]);
        let min_v = y.as_dtype(Dtype::Float32).unwrap().min(false).unwrap();
        let max_v = y.as_dtype(Dtype::Float32).unwrap().max(false).unwrap();
        min_v.eval().unwrap();
        max_v.eval().unwrap();
        assert!(min_v.item_exact::<f32>().is_finite());
        assert!(max_v.item_exact::<f32>().is_finite());
    }
}
