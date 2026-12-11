//! MuseTalk 1.5 2D U-Net (`UNet2DConditionModel`, SD 1.5 topology, `in=8`, `out=4`,
//! `cross_attention_dim=384`) in strict FP16 NHWC with:
//!
//! - Fused 32-group NHWC `GroupNorm` / `GroupNorm + SiLU` Metal kernels (`RESNET_EPS = 1e-5`,
//!   `TF_GN_EPS = 1e-6`),
//! - Load-time L0 `head_dim 40 -> 64` zero-padded pre-alignment (preserves exact `1/sqrt(40)`
//!   attention scale while unlocking MLX's Metal 4 NAX FlashAttention kernel),
//! - Pre-computed `t = 0` timestep embedding cached once at load time.

use std::{collections::HashMap, path::Path};

use lipsync_rs_kernels::{GroupNormEps, fused_group_norm_32_nhwc, fused_group_norm_32_silu_nhwc};
use lipsync_rs_loader::{LoadStats, load_mlx_safetensors_fp16};
use mlx_rs::{
    Array, Dtype,
    fast::{layer_norm, scaled_dot_product_attention},
    nn::{gelu, silu},
    ops::{
        broadcast_to, concatenate, conv2d,
        indexing::{IndexOp, NewAxis},
        split_equal,
    },
};
use tracing::debug;

use crate::error::{MuseTalkError, Result};

const N_HEADS: i32 = 8;
const BLOCK_OUT_CHANNELS: [i32; 4] = [320, 640, 1280, 1280];
const LAYERS_PER_BLOCK: usize = 2;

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

    fn forward_stride2_same(&self, x: &Array) -> Result<Array> {
        let y = conv2d(x, &self.weight, (2, 2), (1, 1), (1, 1), 1)?;
        Ok(y.add(&self.bias)?)
    }
}

#[derive(Debug)]
struct LinearWeights {
    weight_t: Array,
    bias: Option<Array>,
    out_dim: i32,
}

impl LinearWeights {
    fn take(weights: &mut HashMap<String, Array>, prefix: &str, has_bias: bool) -> Result<Self> {
        let raw = take_tensor(weights, &format!("{prefix}.weight"))?;
        let (out_dim, w2d) = match raw.shape() {
            [out_c, 1, 1, in_c] => (*out_c, raw.reshape(&[*out_c, *in_c])?),
            [out_c, _in_c] => (*out_c, raw),
            other => {
                return Err(MuseTalkError::InvalidInput {
                    reason: format!("unexpected linear/1x1-conv shape {other:?} for `{prefix}`"),
                });
            }
        };
        let weight_t = w2d.t();
        let bias = if has_bias {
            Some(take_tensor(weights, &format!("{prefix}.bias"))?)
        } else {
            None
        };
        Ok(Self {
            weight_t,
            bias,
            out_dim,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let y = x.matmul(&self.weight_t)?;
        match &self.bias {
            Some(b) => Ok(y.add(b)?),
            None => Ok(y),
        }
    }
}

#[derive(Debug)]
struct GroupNormWeights {
    weight: Array,
    bias: Array,
    eps: GroupNormEps,
}

impl GroupNormWeights {
    fn take(weights: &mut HashMap<String, Array>, prefix: &str, eps: GroupNormEps) -> Result<Self> {
        let weight = take_tensor(weights, &format!("{prefix}.weight"))?;
        let bias = take_tensor(weights, &format!("{prefix}.bias"))?;
        Ok(Self { weight, bias, eps })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        Ok(fused_group_norm_32_nhwc(
            x,
            &self.weight,
            &self.bias,
            self.eps,
        )?)
    }

    fn forward_silu(&self, x: &Array) -> Result<Array> {
        Ok(fused_group_norm_32_silu_nhwc(
            x,
            &self.weight,
            &self.bias,
            self.eps,
        )?)
    }
}

#[derive(Debug)]
struct LayerNormWeights {
    weight: Array,
    bias: Array,
}

impl LayerNormWeights {
    fn take(weights: &mut HashMap<String, Array>, prefix: &str) -> Result<Self> {
        let weight = take_tensor(weights, &format!("{prefix}.weight"))?;
        let bias = take_tensor(weights, &format!("{prefix}.bias"))?;
        Ok(Self { weight, bias })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        Ok(layer_norm(x, Some(&self.weight), Some(&self.bias), 1e-5)?)
    }
}

#[derive(Debug)]
struct TimestepEmbedding {
    linear_1: LinearWeights,
    linear_2: LinearWeights,
}

impl TimestepEmbedding {
    fn take(weights: &mut HashMap<String, Array>) -> Result<Self> {
        Ok(Self {
            linear_1: LinearWeights::take(weights, "time_embedding.linear_1", true)?,
            linear_2: LinearWeights::take(weights, "time_embedding.linear_2", true)?,
        })
    }

    fn forward(&self, t_emb: &Array) -> Result<Array> {
        let h = silu(&self.linear_1.forward(t_emb)?)?;
        self.linear_2.forward(&h)
    }
}

#[derive(Debug)]
struct ResnetBlock2d {
    norm1: GroupNormWeights,
    conv1: Conv2dWeights,
    time_emb_proj: LinearWeights,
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
        let norm1 =
            GroupNormWeights::take(weights, &format!("{prefix}.norm1"), GroupNormEps::E1e5)?;
        let conv1 = Conv2dWeights::take(weights, &format!("{prefix}.conv1"))?;
        let time_emb_proj = LinearWeights::take(weights, &format!("{prefix}.time_emb_proj"), true)?;
        let norm2 =
            GroupNormWeights::take(weights, &format!("{prefix}.norm2"), GroupNormEps::E1e5)?;
        let conv2 = Conv2dWeights::take(weights, &format!("{prefix}.conv2"))?;
        let conv_shortcut = if has_shortcut {
            Some(LinearWeights::take(
                weights,
                &format!("{prefix}.conv_shortcut"),
                true,
            )?)
        } else {
            None
        };
        Ok(Self {
            norm1,
            conv1,
            time_emb_proj,
            norm2,
            conv2,
            conv_shortcut,
        })
    }

    fn forward(&self, x: &Array, temb_silu: &Array) -> Result<Array> {
        let h = self.conv1.forward_same(&self.norm1.forward_silu(x)?)?;
        let t_proj = self
            .time_emb_proj
            .forward(temb_silu)?
            .index((.., NewAxis, NewAxis, ..));
        let h = h.add(&t_proj)?;
        let h = self.conv2.forward_same(&self.norm2.forward_silu(&h)?)?;
        let skip = match &self.conv_shortcut {
            Some(sc) => sc.forward(x)?,
            None => x.clone(),
        };
        Ok(skip.add(&h)?)
    }
}

#[derive(Debug)]
struct CrossAttention {
    to_q: LinearWeights,
    to_k: LinearWeights,
    to_v: LinearWeights,
    to_out: LinearWeights,
    head_dim_effective: i32,
    scale: f32,
}

impl CrossAttention {
    fn take(weights: &mut HashMap<String, Array>, prefix: &str, query_dim: i32) -> Result<Self> {
        let to_q = LinearWeights::take(weights, &format!("{prefix}.to_q"), false)?;
        let to_k = LinearWeights::take(weights, &format!("{prefix}.to_k"), false)?;
        let to_v = LinearWeights::take(weights, &format!("{prefix}.to_v"), false)?;
        let to_out = LinearWeights::take(weights, &format!("{prefix}.to_out.0"), true)?;
        // Scale ALWAYS uses the unpadded logical head_dim (`query_dim / 8`) so L0 40->64
        // zero-padded pre-alignment remains mathematically identical to unpadded SDPA.
        let orig_head_dim = query_dim / N_HEADS;
        let head_dim_effective = to_q.out_dim / N_HEADS;
        let scale = 1.0_f32 / (orig_head_dim as f32).sqrt();
        Ok(Self {
            to_q,
            to_k,
            to_v,
            to_out,
            head_dim_effective,
            scale,
        })
    }

    fn forward(&self, x: &Array, context: Option<&Array>) -> Result<Array> {
        let kv_in = context.unwrap_or(x);
        let q = self.to_q.forward(x)?;
        let k = self.to_k.forward(kv_in)?;
        let v = self.to_v.forward(kv_in)?;

        let b = x.shape()[0];
        let n_q = x.shape()[1];
        let n_kv = kv_in.shape()[1];
        let d = self.head_dim_effective;

        let q = q
            .reshape(&[b, n_q, N_HEADS, d])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let k = k
            .reshape(&[b, n_kv, N_HEADS, d])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let v = v
            .reshape(&[b, n_kv, N_HEADS, d])?
            .transpose_axes(&[0, 2, 1, 3])?;

        let attn = scaled_dot_product_attention(&q, &k, &v, self.scale, None, None)?;
        let merged = attn
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b, n_q, N_HEADS * d])?;
        self.to_out.forward(&merged)
    }
}

#[derive(Debug)]
struct BasicTransformerBlock {
    norm1: LayerNormWeights,
    attn1: CrossAttention,
    norm2: LayerNormWeights,
    attn2: CrossAttention,
    norm3: LayerNormWeights,
    ff_proj: LinearWeights,
    ff_out: LinearWeights,
}

impl BasicTransformerBlock {
    fn take(weights: &mut HashMap<String, Array>, prefix: &str, dim: i32) -> Result<Self> {
        Ok(Self {
            norm1: LayerNormWeights::take(weights, &format!("{prefix}.norm1"))?,
            attn1: CrossAttention::take(weights, &format!("{prefix}.attn1"), dim)?,
            norm2: LayerNormWeights::take(weights, &format!("{prefix}.norm2"))?,
            attn2: CrossAttention::take(weights, &format!("{prefix}.attn2"), dim)?,
            norm3: LayerNormWeights::take(weights, &format!("{prefix}.norm3"))?,
            ff_proj: LinearWeights::take(weights, &format!("{prefix}.ff.net.0.proj"), true)?,
            ff_out: LinearWeights::take(weights, &format!("{prefix}.ff.net.2"), true)?,
        })
    }

    fn forward(&self, x: &Array, context: &Array) -> Result<Array> {
        let x = x.add(&self.attn1.forward(&self.norm1.forward(x)?, None)?)?;
        let x = x.add(
            &self
                .attn2
                .forward(&self.norm2.forward(&x)?, Some(context))?,
        )?;
        let h = self.ff_proj.forward(&self.norm3.forward(&x)?)?;
        let mut parts = split_equal(&h, 2, -1)?;
        let val = parts.remove(0);
        let gate = parts.remove(0);
        let gated = val.multiply(&gelu(&gate)?)?;
        Ok(x.add(&self.ff_out.forward(&gated)?)?)
    }
}

#[derive(Debug)]
struct Transformer2dModel {
    norm: GroupNormWeights,
    proj_in: LinearWeights,
    block: BasicTransformerBlock,
    proj_out: LinearWeights,
}

impl Transformer2dModel {
    fn take(weights: &mut HashMap<String, Array>, prefix: &str, ch: i32) -> Result<Self> {
        Ok(Self {
            norm: GroupNormWeights::take(weights, &format!("{prefix}.norm"), GroupNormEps::E1e6)?,
            proj_in: LinearWeights::take(weights, &format!("{prefix}.proj_in"), true)?,
            block: BasicTransformerBlock::take(
                weights,
                &format!("{prefix}.transformer_blocks.0"),
                ch,
            )?,
            proj_out: LinearWeights::take(weights, &format!("{prefix}.proj_out"), true)?,
        })
    }

    fn forward(&self, x: &Array, context: &Array) -> Result<Array> {
        let s = x.shape();
        let (b, h, w, c) = (s[0], s[1], s[2], s[3]);
        let y = self
            .proj_in
            .forward(&self.norm.forward(x)?)?
            .reshape(&[b, h * w, c])?;
        let y = self.block.forward(&y, context)?;
        let y = self.proj_out.forward(&y.reshape(&[b, h, w, c])?)?;
        Ok(y.add(x)?)
    }
}

#[derive(Debug)]
struct DownBlock2d {
    resnets: Vec<ResnetBlock2d>,
    attentions: Option<Vec<Transformer2dModel>>,
    downsample: Option<Conv2dWeights>,
}

impl DownBlock2d {
    fn take(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        in_ch: i32,
        out_ch: i32,
        has_cross: bool,
        has_downsample: bool,
    ) -> Result<Self> {
        let mut resnets = Vec::with_capacity(LAYERS_PER_BLOCK);
        for i in 0..LAYERS_PER_BLOCK {
            let has_shortcut = i == 0 && in_ch != out_ch;
            resnets.push(ResnetBlock2d::take(
                weights,
                &format!("{prefix}.resnets.{i}"),
                has_shortcut,
            )?);
        }
        let attentions = if has_cross {
            let mut list = Vec::with_capacity(LAYERS_PER_BLOCK);
            for i in 0..LAYERS_PER_BLOCK {
                list.push(Transformer2dModel::take(
                    weights,
                    &format!("{prefix}.attentions.{i}"),
                    out_ch,
                )?);
            }
            Some(list)
        } else {
            None
        };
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
            attentions,
            downsample,
        })
    }

    fn forward(
        &self,
        mut x: Array,
        temb_silu: &Array,
        context: &Array,
        skips: &mut Vec<Array>,
    ) -> Result<Array> {
        for (i, r) in self.resnets.iter().enumerate() {
            x = r.forward(&x, temb_silu)?;
            if let Some(attns) = &self.attentions {
                x = attns[i].forward(&x, context)?;
            }
            skips.push(x.clone());
        }
        if let Some(ds) = &self.downsample {
            x = ds.forward_stride2_same(&x)?;
            skips.push(x.clone());
        }
        Ok(x)
    }
}

#[derive(Debug)]
struct UpBlock2d {
    resnets: Vec<ResnetBlock2d>,
    attentions: Option<Vec<Transformer2dModel>>,
    upsample: Option<Conv2dWeights>,
}

impl UpBlock2d {
    fn take(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        out_ch: i32,
        has_cross: bool,
        has_upsample: bool,
    ) -> Result<Self> {
        let n_layers = LAYERS_PER_BLOCK + 1;
        let mut resnets = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            // Every up-block ResNet concatenates a skip tensor, so in_ch > out_ch always needs
            // `conv_shortcut`.
            resnets.push(ResnetBlock2d::take(
                weights,
                &format!("{prefix}.resnets.{i}"),
                true,
            )?);
        }
        let attentions = if has_cross {
            let mut list = Vec::with_capacity(n_layers);
            for i in 0..n_layers {
                list.push(Transformer2dModel::take(
                    weights,
                    &format!("{prefix}.attentions.{i}"),
                    out_ch,
                )?);
            }
            Some(list)
        } else {
            None
        };
        let upsample = if has_upsample {
            Some(Conv2dWeights::take(
                weights,
                &format!("{prefix}.upsamplers.0.conv"),
            )?)
        } else {
            None
        };
        Ok(Self {
            resnets,
            attentions,
            upsample,
        })
    }

    fn forward(
        &self,
        mut x: Array,
        skips: &mut Vec<Array>,
        temb_silu: &Array,
        context: &Array,
    ) -> Result<Array> {
        for (i, r) in self.resnets.iter().enumerate() {
            let skip = skips.pop().ok_or_else(|| MuseTalkError::InvalidInput {
                reason: "UNet skip-connection stack underflow".to_owned(),
            })?;
            x = concatenate(&[&x, &skip], -1)?;
            x = r.forward(&x, temb_silu)?;
            if let Some(attns) = &self.attentions {
                x = attns[i].forward(&x, context)?;
            }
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
struct MidBlock2d {
    resnet0: ResnetBlock2d,
    attention: Transformer2dModel,
    resnet1: ResnetBlock2d,
}

impl MidBlock2d {
    fn take(weights: &mut HashMap<String, Array>, ch: i32) -> Result<Self> {
        Ok(Self {
            resnet0: ResnetBlock2d::take(weights, "mid_block.resnets.0", false)?,
            attention: Transformer2dModel::take(weights, "mid_block.attentions.0", ch)?,
            resnet1: ResnetBlock2d::take(weights, "mid_block.resnets.1", false)?,
        })
    }

    fn forward(&self, x: &Array, temb_silu: &Array, context: &Array) -> Result<Array> {
        let x = self.resnet0.forward(x, temb_silu)?;
        let x = self.attention.forward(&x, context)?;
        self.resnet1.forward(&x, temb_silu)
    }
}

/// MuseTalk 1.5 SD 1.5 2D U-Net (`in=8`, `out=4`, `cross_attention_dim=384`) in strict FP16 NHWC.
#[derive(Debug)]
pub struct MuseTalkUnet2d {
    conv_in: Conv2dWeights,
    temb_t0_silu: Array,
    down_blocks: Vec<DownBlock2d>,
    mid_block: MidBlock2d,
    up_blocks: Vec<UpBlock2d>,
    conv_norm_out: GroupNormWeights,
    conv_out: Conv2dWeights,
    load_stats: LoadStats,
}

impl MuseTalkUnet2d {
    /// Loads `unet.safetensors` in strict FP16 with L0 `head_dim 40 -> 64` pre-alignment enabled
    /// by default.
    ///
    /// # Errors
    ///
    /// Returns [`MuseTalkError::Loader`] or [`MuseTalkError::MissingWeight`] on invalid files.
    pub fn from_safetensors(path: &Path) -> Result<Self> {
        Self::from_safetensors_with_options(path, true)
    }

    /// Loads `unet.safetensors` with explicit control over L0 `head_dim 40 -> 64` pre-alignment.
    ///
    /// # Errors
    ///
    /// Returns [`MuseTalkError::Loader`] or [`MuseTalkError::MissingWeight`] on invalid files.
    pub fn from_safetensors_with_options(path: &Path, prealign_l0: bool) -> Result<Self> {
        let (mut weights, load_stats) = load_mlx_safetensors_fp16(path, prealign_l0)?;
        let conv_in = Conv2dWeights::take(&mut weights, "conv_in")?;
        let time_embedding = TimestepEmbedding::take(&mut weights)?;

        let mut down_blocks = Vec::with_capacity(4);
        let mut in_ch = BLOCK_OUT_CHANNELS[0];
        for (i, &out_ch) in BLOCK_OUT_CHANNELS.iter().enumerate() {
            down_blocks.push(DownBlock2d::take(
                &mut weights,
                &format!("down_blocks.{i}"),
                in_ch,
                out_ch,
                i < 3,
                i < 3,
            )?);
            in_ch = out_ch;
        }
        let mid_block = MidBlock2d::take(&mut weights, 1280)?;

        let rev = [1280, 1280, 640, 320];
        let mut up_blocks = Vec::with_capacity(4);
        for (i, &out_ch) in rev.iter().enumerate() {
            up_blocks.push(UpBlock2d::take(
                &mut weights,
                &format!("up_blocks.{i}"),
                out_ch,
                i > 0,
                i < 3,
            )?);
        }
        let conv_norm_out =
            GroupNormWeights::take(&mut weights, "conv_norm_out", GroupNormEps::E1e5)?;
        let conv_out = Conv2dWeights::take(&mut weights, "conv_out")?;

        // Pre-compute the constant `t = 0` timestep embedding (sin(0)=0, cos(0)=1,
        // flip_sin_to_cos=true -> `[1..1 (160), 0..0 (160)]`).
        let mut t0_vec = vec![0.0_f32; 320];
        for v in t0_vec.iter_mut().take(160) {
            *v = 1.0;
        }
        let t0 = Array::from_slice(&t0_vec, &[1, 320]).as_dtype(Dtype::Float16)?;
        let temb_t0_silu = silu(&time_embedding.forward(&t0)?)?;
        temb_t0_silu.eval()?;

        debug!(
            tensors = load_stats.tensor_count,
            l0_padded = load_stats.l0_prealigned_count,
            "loaded MuseTalk 1.5 2D U-Net"
        );

        Ok(Self {
            conv_in,
            temb_t0_silu,
            down_blocks,
            mid_block,
            up_blocks,
            conv_norm_out,
            conv_out,
            load_stats,
        })
    }

    /// Returns weight-loading statistics (tensor count, FP32 casts, L0 pre-aligned tensors).
    #[must_use]
    pub const fn load_stats(&self) -> &LoadStats {
        &self.load_stats
    }

    /// Runs a single-step forward pass at `t = 0` on NHWC 8-channel latents `[B, 32, 32, 8]`
    /// and positional-encoded Whisper audio conditioning `[B, 50, 384]`, returning predicted
    /// 4-channel NHWC latents `[B, 32, 32, 4]`.
    ///
    /// # Errors
    ///
    /// Returns [`MuseTalkError::InvalidInput`] on shape mismatch or propagates MLX errors.
    pub fn forward_nhwc(&self, latent_nhwc: &Array, audio_cond: &Array) -> Result<Array> {
        let ls = latent_nhwc.shape();
        let cs = audio_cond.shape();
        if ls.len() != 4 || ls[3] != 8 {
            return Err(MuseTalkError::InvalidInput {
                reason: format!("expected [B, H, W, 8] NHWC latent input, got {ls:?}"),
            });
        }
        if cs.len() != 3 || cs[0] != ls[0] || cs[2] != 384 {
            return Err(MuseTalkError::InvalidInput {
                reason: format!("expected [B, S, 384] audio conditioning, got {cs:?}"),
            });
        }

        let x_in = ensure_f16(latent_nhwc)?;
        let ctx = ensure_f16(audio_cond)?;

        let mut x = self.conv_in.forward_same(&x_in)?;
        let mut skips = Vec::with_capacity(12);
        skips.push(x.clone());

        for down in &self.down_blocks {
            x = down.forward(x, &self.temb_t0_silu, &ctx, &mut skips)?;
        }
        x = self.mid_block.forward(&x, &self.temb_t0_silu, &ctx)?;
        for up in &self.up_blocks {
            x = up.forward(x, &mut skips, &self.temb_t0_silu, &ctx)?;
        }

        let h = self.conv_norm_out.forward_silu(&x)?;
        self.conv_out.forward_same(&h)
    }
}

fn ensure_f16(x: &Array) -> Result<Array> {
    if x.dtype() == Dtype::Float16 {
        Ok(x.clone())
    } else {
        Ok(x.as_dtype(Dtype::Float16)?)
    }
}

fn take_tensor(weights: &mut HashMap<String, Array>, key: &str) -> Result<Array> {
    weights
        .remove(key)
        .ok_or_else(|| MuseTalkError::MissingWeight {
            key: key.to_owned(),
        })
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use half::f16;

    use super::*;

    #[test]
    #[ignore = "requires local musetalk-1.5-fp16 unet.safetensors"]
    fn test_should_match_prealigned_and_unaligned_unet_forward_within_fp16_tolerance() {
        let path = PathBuf::from(
            "/Users/tchen/.gemini/antigravity-cli/brain/2e07334a-f6e3-4fc6-bf23-e7d6b8fe1546/\
             scratch/ab_test/weights/musetalk-1.5-fp16/unet.safetensors",
        );
        let unet_pad = MuseTalkUnet2d::from_safetensors_with_options(&path, true).unwrap();
        let unet_raw = MuseTalkUnet2d::from_safetensors_with_options(&path, false).unwrap();
        assert_eq!(unet_pad.load_stats().l0_prealigned_count, 20);
        assert_eq!(unet_raw.load_stats().l0_prealigned_count, 0);

        let lat_data: Vec<f16> = (0..(2 * 32 * 32 * 8))
            .map(|i| f16::from_f32(((i % 29) as f32 - 14.0) * 0.05))
            .collect();
        let aud_data: Vec<f16> = (0..(2 * 50 * 384))
            .map(|i| f16::from_f32(((i % 19) as f32 - 9.0) * 0.04))
            .collect();
        let lat = Array::from_slice(&lat_data, &[2, 32, 32, 8]);
        let aud = Array::from_slice(&aud_data, &[2, 50, 384]);

        let y_pad = unet_pad.forward_nhwc(&lat, &aud).unwrap();
        let y_raw = unet_raw.forward_nhwc(&lat, &aud).unwrap();
        y_pad.eval().unwrap();
        y_raw.eval().unwrap();
        assert_eq!(y_pad.shape(), &[2, 32, 32, 4]);

        let max_err = y_pad
            .as_dtype(Dtype::Float32)
            .unwrap()
            .subtract(y_raw.as_dtype(Dtype::Float32).unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .max(false)
            .unwrap();
        max_err.eval().unwrap();
        let err = max_err.item_exact::<f32>();
        assert!(
            err < 5e-3,
            "L0 pre-aligned vs unaligned UNet diff too large: {err}"
        );
    }
}
