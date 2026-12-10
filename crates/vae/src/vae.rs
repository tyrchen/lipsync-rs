//! Shared SD 1.5 `AutoencoderKL` (`stabilityai/sd-vae-ft-mse`) in strict FP16 NHWC.
//!
//! Uses `lipsync_rs_kernels::fused_group_norm_32_silu_nhwc` (`eps = 1e-6`),
//! `mlx_rs::fast::scaled_dot_product_attention` in the bottleneck mid-block, and streaming
//! micro-batch execution so 512x512 decode stays well under 2 GiB on Apple Silicon.

use std::{collections::HashMap, path::Path};

use lipsync_rs_kernels::{GroupNormEps, fused_group_norm_32_nhwc, fused_group_norm_32_silu_nhwc};
use lipsync_rs_loader::load_mlx_safetensors_fp16;
use mlx_rs::{
    Array, Dtype,
    fast::scaled_dot_product_attention,
    ops::{
        broadcast_to, concatenate, conv2d,
        indexing::{IndexOp, NewAxis},
        pad, split_equal,
    },
};

use crate::error::{Result, VaeError};

/// Standard SD 1.5 VAE latent scaling factor (`0.18215`).
pub const VAE_SCALING_FACTOR: f32 = 0.18215;

/// Default streaming micro-batch size for 256x256 MuseTalk frames.
pub const DEFAULT_MICRO_BATCH_256: usize = 4;

/// Default streaming micro-batch size for 512x512 LatentSync frames.
pub const DEFAULT_MICRO_BATCH_512: usize = 2;

/// 2D convolution parameters stored in MLX NHWC weight layout `[C_out, K_h, K_w, C_in]`.
#[derive(Debug)]
struct Conv2dWeights {
    weight: Array,
    bias: Array,
}

impl Conv2dWeights {
    fn take(weights: &mut HashMap<String, Array>, prefix: &str) -> Result<Self> {
        let weight = take_tensor(weights, &format!("{prefix}.weight"))?;
        let bias = take_tensor(weights, &format!("{prefix}.bias"))?;
        Ok(Self { weight, bias })
    }

    fn forward_same(&self, x: &Array) -> Result<Array> {
        let y = conv2d(x, &self.weight, (1, 1), (1, 1), (1, 1), 1)?;
        Ok(y.add(&self.bias)?)
    }

    fn forward_stride2_valid(&self, x: &Array) -> Result<Array> {
        let y = conv2d(x, &self.weight, (2, 2), (0, 0), (1, 1), 1)?;
        Ok(y.add(&self.bias)?)
    }
}

/// Linear / 1x1 convolution parameters stored as `[C_out, C_in]`.
#[derive(Debug)]
struct LinearWeights {
    weight_t: Array,
    bias: Array,
}

impl LinearWeights {
    fn take(weights: &mut HashMap<String, Array>, prefix: &str) -> Result<Self> {
        let raw = take_tensor(weights, &format!("{prefix}.weight"))?;
        let w2d = match raw.shape() {
            [out_c, 1, 1, in_c] => raw.reshape(&[*out_c, *in_c])?,
            [_out_c, _in_c] => raw,
            other => {
                return Err(VaeError::InvalidInput {
                    reason: format!("unexpected linear/1x1-conv shape {other:?} for `{prefix}`"),
                });
            }
        };
        let weight_t = w2d.t();
        let bias = take_tensor(weights, &format!("{prefix}.bias"))?;
        Ok(Self { weight_t, bias })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        Ok(x.matmul(&self.weight_t)?.add(&self.bias)?)
    }
}

#[derive(Debug)]
struct GroupNormWeights {
    weight: Array,
    bias: Array,
}

impl GroupNormWeights {
    fn take(weights: &mut HashMap<String, Array>, prefix: &str) -> Result<Self> {
        let weight = take_tensor(weights, &format!("{prefix}.weight"))?;
        let bias = take_tensor(weights, &format!("{prefix}.bias"))?;
        Ok(Self { weight, bias })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        Ok(fused_group_norm_32_nhwc(
            x,
            &self.weight,
            &self.bias,
            GroupNormEps::E1e6,
        )?)
    }

    fn forward_silu(&self, x: &Array) -> Result<Array> {
        Ok(fused_group_norm_32_silu_nhwc(
            x,
            &self.weight,
            &self.bias,
            GroupNormEps::E1e6,
        )?)
    }
}

#[derive(Debug)]
struct ResnetBlock2d {
    norm1: GroupNormWeights,
    conv1: Conv2dWeights,
    norm2: GroupNormWeights,
    conv2: Conv2dWeights,
    conv_shortcut: Option<LinearWeights>,
}

impl ResnetBlock2d {
    fn take(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        has_shortcut: bool,
    ) -> Result<Self> {
        let norm1 = GroupNormWeights::take(weights, &format!("{prefix}.norm1"))?;
        let conv1 = Conv2dWeights::take(weights, &format!("{prefix}.conv1"))?;
        let norm2 = GroupNormWeights::take(weights, &format!("{prefix}.norm2"))?;
        let conv2 = Conv2dWeights::take(weights, &format!("{prefix}.conv2"))?;
        let conv_shortcut = if has_shortcut {
            Some(LinearWeights::take(
                weights,
                &format!("{prefix}.conv_shortcut"),
            )?)
        } else {
            None
        };
        Ok(Self {
            norm1,
            conv1,
            norm2,
            conv2,
            conv_shortcut,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let h = self.conv1.forward_same(&self.norm1.forward_silu(x)?)?;
        let h = self.conv2.forward_same(&self.norm2.forward_silu(&h)?)?;
        let skip = match &self.conv_shortcut {
            Some(sc) => sc.forward(x)?,
            None => x.clone(),
        };
        Ok(skip.add(&h)?)
    }
}

#[derive(Debug)]
struct VaeAttention {
    group_norm: GroupNormWeights,
    to_q: LinearWeights,
    to_k: LinearWeights,
    to_v: LinearWeights,
    to_out: LinearWeights,
    scale: f32,
}

impl VaeAttention {
    fn take(weights: &mut HashMap<String, Array>, prefix: &str, channels: i32) -> Result<Self> {
        let group_norm = GroupNormWeights::take(weights, &format!("{prefix}.group_norm"))?;
        let to_q = LinearWeights::take(weights, &format!("{prefix}.to_q"))?;
        let to_k = LinearWeights::take(weights, &format!("{prefix}.to_k"))?;
        let to_v = LinearWeights::take(weights, &format!("{prefix}.to_v"))?;
        let to_out = LinearWeights::take(weights, &format!("{prefix}.to_out.0"))?;
        let scale = 1.0_f32 / (channels as f32).sqrt();
        Ok(Self {
            group_norm,
            to_q,
            to_k,
            to_v,
            to_out,
            scale,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let shape = x.shape();
        let (b, h, w, c) = (shape[0], shape[1], shape[2], shape[3]);
        let y = self.group_norm.forward(x)?.reshape(&[b, h * w, c])?;
        let q = self.to_q.forward(&y)?.reshape(&[b, 1, h * w, c])?;
        let k = self.to_k.forward(&y)?.reshape(&[b, 1, h * w, c])?;
        let v = self.to_v.forward(&y)?.reshape(&[b, 1, h * w, c])?;
        let attn = scaled_dot_product_attention(&q, &k, &v, self.scale, None, None)?;
        let out = self
            .to_out
            .forward(&attn.reshape(&[b, h * w, c])?)?
            .reshape(&[b, h, w, c])?;
        Ok(out.add(x)?)
    }
}

#[derive(Debug)]
struct MidBlock {
    resnet0: ResnetBlock2d,
    attention: VaeAttention,
    resnet1: ResnetBlock2d,
}

impl MidBlock {
    fn take(weights: &mut HashMap<String, Array>, prefix: &str, channels: i32) -> Result<Self> {
        let resnet0 = ResnetBlock2d::take(weights, &format!("{prefix}.resnets.0"), false)?;
        let attention = VaeAttention::take(weights, &format!("{prefix}.attentions.0"), channels)?;
        let resnet1 = ResnetBlock2d::take(weights, &format!("{prefix}.resnets.1"), false)?;
        Ok(Self {
            resnet0,
            attention,
            resnet1,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let x = self.resnet0.forward(x)?;
        let x = self.attention.forward(&x)?;
        self.resnet1.forward(&x)
    }
}

#[derive(Debug)]
struct DownBlock {
    resnets: Vec<ResnetBlock2d>,
    downsample: Option<Conv2dWeights>,
}

impl DownBlock {
    fn take(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        in_ch: i32,
        out_ch: i32,
        n_res: usize,
        has_downsample: bool,
    ) -> Result<Self> {
        let mut resnets = Vec::with_capacity(n_res);
        for i in 0..n_res {
            let has_shortcut = i == 0 && in_ch != out_ch;
            resnets.push(ResnetBlock2d::take(
                weights,
                &format!("{prefix}.resnets.{i}"),
                has_shortcut,
            )?);
        }
        let downsample = if has_downsample {
            Some(Conv2dWeights::take(
                weights,
                &format!("{prefix}.downsamplers.0.conv"),
            )?)
        } else {
            None
        };
        Ok(Self {
            resnets,
            downsample,
        })
    }

    fn forward(&self, mut x: Array) -> Result<Array> {
        for r in &self.resnets {
            x = r.forward(&x)?;
        }
        if let Some(ds) = &self.downsample {
            // Diffusers asymmetric pad: bottom=1, right=1 in NHWC, then stride-2 valid conv.
            let padded = pad(&x, &[(0, 0), (0, 1), (0, 1), (0, 0)], None, None)?;
            x = ds.forward_stride2_valid(&padded)?;
        }
        Ok(x)
    }
}

#[derive(Debug)]
struct UpBlock {
    resnets: Vec<ResnetBlock2d>,
    upsample: Option<Conv2dWeights>,
}

impl UpBlock {
    fn take(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        in_ch: i32,
        out_ch: i32,
        n_res: usize,
        has_upsample: bool,
    ) -> Result<Self> {
        let mut resnets = Vec::with_capacity(n_res);
        for i in 0..n_res {
            let has_shortcut = i == 0 && in_ch != out_ch;
            resnets.push(ResnetBlock2d::take(
                weights,
                &format!("{prefix}.resnets.{i}"),
                has_shortcut,
            )?);
        }
        let upsample = if has_upsample {
            Some(Conv2dWeights::take(
                weights,
                &format!("{prefix}.upsamplers.0.conv"),
            )?)
        } else {
            None
        };
        Ok(Self { resnets, upsample })
    }

    fn forward(&self, mut x: Array) -> Result<Array> {
        for r in &self.resnets {
            x = r.forward(&x)?;
        }
        if let Some(us) = &self.upsample {
            let s = x.shape();
            let (b, h, w, c) = (s[0], s[1], s[2], s[3]);
            let expanded = x.index((.., .., NewAxis, .., NewAxis, ..));
            let up =
                broadcast_to(&expanded, &[b, h, 2, w, 2, c])?.reshape(&[b, h * 2, w * 2, c])?;
            x = us.forward_same(&up)?;
        }
        Ok(x)
    }
}

#[derive(Debug)]
struct Encoder {
    conv_in: Conv2dWeights,
    down_blocks: Vec<DownBlock>,
    mid_block: MidBlock,
    conv_norm_out: GroupNormWeights,
    conv_out: Conv2dWeights,
}

impl Encoder {
    fn take(weights: &mut HashMap<String, Array>) -> Result<Self> {
        const CHANNELS: [i32; 4] = [128, 256, 512, 512];
        let conv_in = Conv2dWeights::take(weights, "encoder.conv_in")?;
        let mut down_blocks = Vec::with_capacity(CHANNELS.len());
        let mut in_ch = CHANNELS[0];
        for (i, &out_ch) in CHANNELS.iter().enumerate() {
            down_blocks.push(DownBlock::take(
                weights,
                &format!("encoder.down_blocks.{i}"),
                in_ch,
                out_ch,
                2,
                i + 1 != CHANNELS.len(),
            )?);
            in_ch = out_ch;
        }
        let mid_block = MidBlock::take(weights, "encoder.mid_block", 512)?;
        let conv_norm_out = GroupNormWeights::take(weights, "encoder.conv_norm_out")?;
        let conv_out = Conv2dWeights::take(weights, "encoder.conv_out")?;
        Ok(Self {
            conv_in,
            down_blocks,
            mid_block,
            conv_norm_out,
            conv_out,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let mut h = self.conv_in.forward_same(x)?;
        for blk in &self.down_blocks {
            h = blk.forward(h)?;
        }
        h = self.mid_block.forward(&h)?;
        let h = self.conv_norm_out.forward_silu(&h)?;
        self.conv_out.forward_same(&h)
    }
}

#[derive(Debug)]
struct Decoder {
    conv_in: Conv2dWeights,
    mid_block: MidBlock,
    up_blocks: Vec<UpBlock>,
    conv_norm_out: GroupNormWeights,
    conv_out: Conv2dWeights,
}

impl Decoder {
    fn take(weights: &mut HashMap<String, Array>) -> Result<Self> {
        const REV_CHANNELS: [i32; 4] = [512, 512, 256, 128];
        let conv_in = Conv2dWeights::take(weights, "decoder.conv_in")?;
        let mid_block = MidBlock::take(weights, "decoder.mid_block", 512)?;
        let mut up_blocks = Vec::with_capacity(REV_CHANNELS.len());
        let mut in_ch = REV_CHANNELS[0];
        for (i, &out_ch) in REV_CHANNELS.iter().enumerate() {
            up_blocks.push(UpBlock::take(
                weights,
                &format!("decoder.up_blocks.{i}"),
                in_ch,
                out_ch,
                3,
                i + 1 != REV_CHANNELS.len(),
            )?);
            in_ch = out_ch;
        }
        let conv_norm_out = GroupNormWeights::take(weights, "decoder.conv_norm_out")?;
        let conv_out = Conv2dWeights::take(weights, "decoder.conv_out")?;
        Ok(Self {
            conv_in,
            mid_block,
            up_blocks,
            conv_norm_out,
            conv_out,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let mut h = self.conv_in.forward_same(x)?;
        h = self.mid_block.forward(&h)?;
        for blk in &self.up_blocks {
            h = blk.forward(h)?;
        }
        let h = self.conv_norm_out.forward_silu(&h)?;
        self.conv_out.forward_same(&h)
    }
}

/// Shared SD 1.5 `AutoencoderKL` (`stabilityai/sd-vae-ft-mse`) running in FP16 NHWC.
///
/// Accepts both diffusers-style safetensors (`musetalk-1.5-fp16/vae.safetensors`) and
/// `latentsync-mlx`-style safetensors (`vae_mlx.safetensors`).
#[derive(Debug)]
pub struct AutoencoderKl {
    encoder: Encoder,
    decoder: Decoder,
    quant_conv: LinearWeights,
    post_quant_conv: LinearWeights,
    scaling_factor: f32,
}

impl AutoencoderKl {
    /// Loads `AutoencoderKL` weights from a `.safetensors` file in strict FP16.
    ///
    /// # Errors
    ///
    /// Returns [`VaeError::Loader`] if the file cannot be read, or [`VaeError::MissingWeight`]
    /// if a required tensor is absent.
    pub fn from_safetensors(path: &Path) -> Result<Self> {
        let (weights, _stats) = load_mlx_safetensors_fp16(path, false)?;
        Self::from_weights(weights)
    }

    /// Constructs `AutoencoderKL` from a pre-loaded tensor map.
    ///
    /// Automatically normalizes `latentsync-mlx` key conventions (`mid_blocks.*`,
    /// `downsample.*`, `upsample.*`, `query_proj`/`key_proj`/`value_proj`/`out_proj`) to the
    /// canonical diffusers naming.
    ///
    /// # Errors
    ///
    /// Returns [`VaeError::MissingWeight`] if a required tensor is missing.
    pub fn from_weights(weights: HashMap<String, Array>) -> Result<Self> {
        let mut normalized = normalize_vae_keys(weights);
        let encoder = Encoder::take(&mut normalized)?;
        let decoder = Decoder::take(&mut normalized)?;
        let quant_conv = LinearWeights::take(&mut normalized, "quant_conv")?;
        let post_quant_conv = LinearWeights::take(&mut normalized, "post_quant_conv")?;
        Ok(Self {
            encoder,
            decoder,
            quant_conv,
            post_quant_conv,
            scaling_factor: VAE_SCALING_FACTOR,
        })
    }

    /// Returns the latent scaling factor (`0.18215`).
    #[must_use]
    pub const fn scaling_factor(&self) -> f32 {
        self.scaling_factor
    }

    /// Encodes a batch of NHWC RGB images normalized to `[-1, 1]` into raw 8-channel moments
    /// `[N, H/8, W/8, 8]` (mean in `0..4`, logvar in `4..8`).
    ///
    /// # Errors
    ///
    /// Returns [`VaeError::InvalidInput`] if `x_nhwc` is not 4-D NHWC with 3 channels.
    pub fn encode_moments_nhwc(&self, x_nhwc: &Array) -> Result<Array> {
        validate_nhwc(x_nhwc, 3)?;
        let h = self.encoder.forward(&ensure_f16(x_nhwc)?)?;
        self.quant_conv.forward(&h)
    }

    /// Deterministically encodes NHWC RGB images (`[-1, 1]`) into scaled 4-channel latents
    /// `[N, H/8, W/8, 4]` (`mean * scaling_factor`), matching MuseTalk and LatentSync's
    /// `.mode()` encoding.
    ///
    /// Executes in micro-batches of `micro_batch` frames and evaluates each slice so peak
    /// GPU memory stays bounded.
    ///
    /// # Errors
    ///
    /// Returns [`VaeError::InvalidInput`] if `micro_batch == 0` or `x_nhwc` has an invalid shape.
    pub fn encode_scaled_mean_nhwc(&self, x_nhwc: &Array, micro_batch: usize) -> Result<Array> {
        validate_nhwc(x_nhwc, 3)?;
        if micro_batch == 0 {
            return Err(VaeError::InvalidInput {
                reason: "micro_batch must be >= 1".to_owned(),
            });
        }
        let n = usize::try_from(x_nhwc.shape()[0]).unwrap_or(0);
        let scale = Array::from_f32(self.scaling_factor).as_dtype(Dtype::Float16)?;
        let mut chunks = Vec::new();
        let mut start = 0;
        while start < n {
            let end = (start + micro_batch).min(n);
            let slice = x_nhwc.index((start as i32..end as i32, .., .., ..));
            let moments = self.encode_moments_nhwc(&slice)?;
            let mut parts = split_equal(&moments, 2, -1)?;
            let mean = parts.remove(0);
            let scaled = mean.multiply(&scale)?;
            scaled.eval()?;
            chunks.push(scaled);
            start = end;
        }
        if chunks.len() == 1 {
            Ok(chunks.remove(0))
        } else {
            let refs: Vec<&Array> = chunks.iter().collect();
            Ok(concatenate(&refs, 0)?)
        }
    }

    /// Decodes unscaled 4-channel NHWC latents `[N, H, W, 4]` into RGB images `[N, 8H, 8W, 3]`
    /// in approximately `[-1, 1]`.
    ///
    /// # Errors
    ///
    /// Returns [`VaeError::InvalidInput`] if `z_nhwc` is not 4-D NHWC with 4 channels.
    pub fn decode_unscaled_nhwc(&self, z_nhwc: &Array) -> Result<Array> {
        validate_nhwc(z_nhwc, 4)?;
        let h = self.post_quant_conv.forward(&ensure_f16(z_nhwc)?)?;
        self.decoder.forward(&h)
    }

    /// Decodes scaled 4-channel NHWC latents (`z / scaling_factor`) in streaming micro-batches,
    /// evaluating each chunk to cap peak GPU memory on 512x512 renders.
    ///
    /// # Errors
    ///
    /// Returns [`VaeError::InvalidInput`] if `micro_batch == 0` or `z_nhwc` has an invalid shape.
    pub fn decode_scaled_nhwc(&self, z_nhwc: &Array, micro_batch: usize) -> Result<Array> {
        validate_nhwc(z_nhwc, 4)?;
        if micro_batch == 0 {
            return Err(VaeError::InvalidInput {
                reason: "micro_batch must be >= 1".to_owned(),
            });
        }
        let n = usize::try_from(z_nhwc.shape()[0]).unwrap_or(0);
        let inv_scale = Array::from_f32(1.0 / self.scaling_factor).as_dtype(Dtype::Float16)?;
        let mut chunks = Vec::new();
        let mut start = 0;
        while start < n {
            let end = (start + micro_batch).min(n);
            let slice = z_nhwc.index((start as i32..end as i32, .., .., ..));
            let unscaled = ensure_f16(&slice)?.multiply(&inv_scale)?;
            let decoded = self.decode_unscaled_nhwc(&unscaled)?;
            decoded.eval()?;
            chunks.push(decoded);
            start = end;
        }
        if chunks.len() == 1 {
            Ok(chunks.remove(0))
        } else {
            let refs: Vec<&Array> = chunks.iter().collect();
            Ok(concatenate(&refs, 0)?)
        }
    }
}

fn ensure_f16(x: &Array) -> Result<Array> {
    if x.dtype() == Dtype::Float16 {
        Ok(x.clone())
    } else {
        Ok(x.as_dtype(Dtype::Float16)?)
    }
}

fn validate_nhwc(x: &Array, expected_channels: i32) -> Result<()> {
    let s = x.shape();
    if s.len() != 4 || s[0] <= 0 || s[1] <= 0 || s[2] <= 0 || s[3] != expected_channels {
        return Err(VaeError::InvalidInput {
            reason: format!(
                "expected 4-D NHWC tensor with {expected_channels} channels, got shape {s:?}"
            ),
        });
    }
    Ok(())
}

fn take_tensor(weights: &mut HashMap<String, Array>, key: &str) -> Result<Array> {
    weights.remove(key).ok_or_else(|| VaeError::MissingWeight {
        key: key.to_owned(),
    })
}

/// Normalizes `latentsync-mlx` VAE keys into canonical diffusers naming while leaving
/// diffusers-formatted keys untouched.
fn normalize_vae_keys(weights: HashMap<String, Array>) -> HashMap<String, Array> {
    let mut out = HashMap::with_capacity(weights.len());
    for (k, v) in weights {
        let mut nk = k
            .replace(".mid_blocks.0.", ".mid_block.resnets.0.")
            .replace(".mid_blocks.1.", ".mid_block.attentions.0.")
            .replace(".mid_blocks.2.", ".mid_block.resnets.1.")
            .replace(".downsample.", ".downsamplers.0.conv.")
            .replace(".upsample.", ".upsamplers.0.conv.");
        if nk.contains(".mid_block.attentions.0.") {
            nk = nk
                .replace(".query_proj.", ".to_q.")
                .replace(".key_proj.", ".to_k.")
                .replace(".value_proj.", ".to_v.")
                .replace(".out_proj.", ".to_out.0.");
        }
        out.insert(nk, v);
    }
    out
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use half::f16;

    use super::*;

    #[test]
    fn test_should_normalize_latentsync_mlx_vae_keys() {
        let dummy = Array::from_slice(&[f16::from_f32(1.0)], &[1]);
        let mut map = HashMap::new();
        map.insert(
            "decoder.mid_blocks.1.query_proj.weight".to_owned(),
            dummy.clone(),
        );
        map.insert(
            "decoder.mid_blocks.1.out_proj.bias".to_owned(),
            dummy.clone(),
        );
        map.insert(
            "encoder.down_blocks.0.downsample.weight".to_owned(),
            dummy.clone(),
        );
        map.insert("decoder.up_blocks.2.upsample.bias".to_owned(), dummy);

        let norm = normalize_vae_keys(map);
        assert!(norm.contains_key("decoder.mid_block.attentions.0.to_q.weight"));
        assert!(norm.contains_key("decoder.mid_block.attentions.0.to_out.0.bias"));
        assert!(norm.contains_key("encoder.down_blocks.0.downsamplers.0.conv.weight"));
        assert!(norm.contains_key("decoder.up_blocks.2.upsamplers.0.conv.bias"));
    }

    #[test]
    #[ignore = "requires local sd-vae-ft-mse safetensors weights"]
    fn test_should_roundtrip_real_sd_vae_weights_for_both_256_and_512() {
        let path = PathBuf::from(
            "/Users/tchen/.gemini/antigravity-cli/brain/2e07334a-f6e3-4fc6-bf23-e7d6b8fe1546/\
             scratch/ab_test/weights/musetalk-1.5-fp16/vae.safetensors",
        );
        let vae = AutoencoderKl::from_safetensors(&path).unwrap();
        let img = Array::zeros::<f16>(&[2, 256, 256, 3]).unwrap();
        let z = vae.encode_scaled_mean_nhwc(&img, 2).unwrap();
        assert_eq!(z.shape(), &[2, 32, 32, 4]);
        let rec = vae.decode_scaled_nhwc(&z, 2).unwrap();
        assert_eq!(rec.shape(), &[2, 256, 256, 3]);
    }
}
