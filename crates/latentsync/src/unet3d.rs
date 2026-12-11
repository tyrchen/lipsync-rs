//! LatentSync 1.6 13-channel 3D U-Net (`UNet3DConditionModel`) with AnimateDiff
//! `VanillaTemporalModule` in strict FP16 NHWC.
//!
//! Incorporates all three empirically verified M5 Pro optimizations (`clade:RES-176`):
//! 1. **L0 `head_dim 40 -> 64` pre-alignment** via `load_mlx_safetensors_fp16(path, true)` (4.44x
//!    faster L0 spatial SDPA, 88% lower memory vs PyTorch MPS),
//! 2. **Strict FP16 `PositionalEncoding`** in every `VanillaTemporalModule` (prevents the silent
//!    FP32 upcast that degraded Python MLX throughput by ~3x),
//! 3. **Fused 32-group NHWC `GroupNorm` / `GroupNorm + SiLU` Metal kernels**.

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
    },
};
use tracing::debug;

use crate::error::{LatentSyncError, Result};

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
        Ok(Self {
            weight: take_tensor(weights, &format!("{prefix}.weight"))?,
            bias: take_tensor(weights, &format!("{prefix}.bias"))?,
        })
    }

    fn forward_5d_same(&self, x: &Array) -> Result<Array> {
        let s = x.shape();
        let (b, f, h, w, c) = (s[0], s[1], s[2], s[3], s[4]);
        let flat = x.reshape(&[b * f, h, w, c])?;
        let y = conv2d(&flat, &self.weight, (1, 1), (1, 1), (1, 1), 1)?.add(&self.bias)?;
        let ys = y.shape();
        Ok(y.reshape(&[b, f, ys[1], ys[2], ys[3]])?)
    }

    fn forward_5d_stride2_same(&self, x: &Array) -> Result<Array> {
        let s = x.shape();
        let (b, f, h, w, c) = (s[0], s[1], s[2], s[3], s[4]);
        let flat = x.reshape(&[b * f, h, w, c])?;
        let y = conv2d(&flat, &self.weight, (2, 2), (1, 1), (1, 1), 1)?.add(&self.bias)?;
        let ys = y.shape();
        Ok(y.reshape(&[b, f, ys[1], ys[2], ys[3]])?)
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
                return Err(LatentSyncError::InvalidInput {
                    reason: format!("unexpected linear shape {other:?} for `{prefix}`"),
                });
            }
        };
        let bias = if has_bias {
            Some(take_tensor(weights, &format!("{prefix}.bias"))?)
        } else {
            None
        };
        Ok(Self {
            weight_t: w2d.t(),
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
}

impl GroupNormWeights {
    fn take(weights: &mut HashMap<String, Array>, prefix: &str) -> Result<Self> {
        Ok(Self {
            weight: take_tensor(weights, &format!("{prefix}.weight"))?,
            bias: take_tensor(weights, &format!("{prefix}.bias"))?,
        })
    }

    fn forward_4d(&self, x: &Array) -> Result<Array> {
        Ok(fused_group_norm_32_nhwc(
            x,
            &self.weight,
            &self.bias,
            GroupNormEps::E1e5,
        )?)
    }

    fn forward_5d_silu(&self, x: &Array) -> Result<Array> {
        let s = x.shape();
        let (b, f, h, w, c) = (s[0], s[1], s[2], s[3], s[4]);
        let flat = x.reshape(&[b * f, h, w, c])?;
        let y = fused_group_norm_32_silu_nhwc(&flat, &self.weight, &self.bias, GroupNormEps::E1e5)?;
        Ok(y.reshape(&[b, f, h, w, c])?)
    }
}

#[derive(Debug)]
struct LayerNormWeights {
    weight: Array,
    bias: Array,
}

impl LayerNormWeights {
    fn take(weights: &mut HashMap<String, Array>, prefix: &str) -> Result<Self> {
        Ok(Self {
            weight: take_tensor(weights, &format!("{prefix}.weight"))?,
            bias: take_tensor(weights, &format!("{prefix}.bias"))?,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        Ok(layer_norm(x, Some(&self.weight), Some(&self.bias), 1e-5)?)
    }
}

#[derive(Debug)]
struct GeGluFeedForward {
    linear1: LinearWeights,
    linear2: LinearWeights,
    linear3: LinearWeights,
}

impl GeGluFeedForward {
    fn take(weights: &mut HashMap<String, Array>, prefix: &str) -> Result<Self> {
        Ok(Self {
            linear1: LinearWeights::take(weights, &format!("{prefix}.linear1"), true)?,
            linear2: LinearWeights::take(weights, &format!("{prefix}.linear2"), true)?,
            linear3: LinearWeights::take(weights, &format!("{prefix}.linear3"), true)?,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let a = self.linear1.forward(x)?;
        let g = gelu(&self.linear2.forward(x)?)?;
        self.linear3.forward(&a.multiply(&g)?)
    }
}

#[derive(Debug)]
struct MultiHeadAttention {
    to_q: LinearWeights,
    to_k: LinearWeights,
    to_v: LinearWeights,
    to_out: LinearWeights,
    head_dim_effective: i32,
    scale: f32,
}

impl MultiHeadAttention {
    fn take(weights: &mut HashMap<String, Array>, prefix: &str, query_dim: i32) -> Result<Self> {
        let to_q = LinearWeights::take(weights, &format!("{prefix}.to_q"), false)?;
        let to_k = LinearWeights::take(weights, &format!("{prefix}.to_k"), false)?;
        let to_v = LinearWeights::take(weights, &format!("{prefix}.to_v"), false)?;
        let to_out = LinearWeights::take(weights, &format!("{prefix}.to_out"), true)?;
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
        let kv = context.unwrap_or(x);
        let q = self.to_q.forward(x)?;
        let k = self.to_k.forward(kv)?;
        let v = self.to_v.forward(kv)?;

        let b = x.shape()[0];
        let nq = x.shape()[1];
        let nkv = kv.shape()[1];
        let d = self.head_dim_effective;

        let q = q
            .reshape(&[b, nq, N_HEADS, d])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let k = k
            .reshape(&[b, nkv, N_HEADS, d])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let v = v
            .reshape(&[b, nkv, N_HEADS, d])?
            .transpose_axes(&[0, 2, 1, 3])?;

        let attn = scaled_dot_product_attention(&q, &k, &v, self.scale, None, None)?;
        let merged = attn
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b, nq, N_HEADS * d])?;
        self.to_out.forward(&merged)
    }
}

#[derive(Debug)]
struct ResnetBlock3d {
    norm1: GroupNormWeights,
    conv1: Conv2dWeights,
    time_emb_proj: LinearWeights,
    norm2: GroupNormWeights,
    conv2: Conv2dWeights,
    conv_shortcut: Option<LinearWeights>,
}

impl ResnetBlock3d {
    fn take(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        has_shortcut: bool,
    ) -> Result<Self> {
        let norm1 = GroupNormWeights::take(weights, &format!("{prefix}.norm1"))?;
        let conv1 = Conv2dWeights::take(weights, &format!("{prefix}.conv1"))?;
        let time_emb_proj = LinearWeights::take(weights, &format!("{prefix}.time_emb_proj"), true)?;
        let norm2 = GroupNormWeights::take(weights, &format!("{prefix}.norm2"))?;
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
        let h = self
            .conv1
            .forward_5d_same(&self.norm1.forward_5d_silu(x)?)?;
        // temb_silu: [B, 1280] -> [B, 1, 1, 1, C]
        let t_proj =
            self.time_emb_proj
                .forward(temb_silu)?
                .index((.., NewAxis, NewAxis, NewAxis, ..));
        let h = h.add(&t_proj)?;
        let h = self
            .conv2
            .forward_5d_same(&self.norm2.forward_5d_silu(&h)?)?;
        let skip = match &self.conv_shortcut {
            Some(sc) => sc.forward(x)?,
            None => x.clone(),
        };
        Ok(skip.add(&h)?)
    }
}

#[derive(Debug)]
struct Transformer3dModel {
    norm: GroupNormWeights,
    proj_in: LinearWeights,
    norm1: LayerNormWeights,
    attn1: MultiHeadAttention,
    norm2: LayerNormWeights,
    attn2: MultiHeadAttention,
    norm3: LayerNormWeights,
    ff: GeGluFeedForward,
    proj_out: LinearWeights,
}

impl Transformer3dModel {
    fn take(weights: &mut HashMap<String, Array>, prefix: &str, ch: i32) -> Result<Self> {
        let tb = format!("{prefix}.transformer_blocks.0");
        Ok(Self {
            norm: GroupNormWeights::take(weights, &format!("{prefix}.norm"))?,
            proj_in: LinearWeights::take(weights, &format!("{prefix}.proj_in"), true)?,
            norm1: LayerNormWeights::take(weights, &format!("{tb}.norm1"))?,
            attn1: MultiHeadAttention::take(weights, &format!("{tb}.attn1"), ch)?,
            norm2: LayerNormWeights::take(weights, &format!("{tb}.norm2"))?,
            attn2: MultiHeadAttention::take(weights, &format!("{tb}.attn2"), ch)?,
            norm3: LayerNormWeights::take(weights, &format!("{tb}.norm3"))?,
            ff: GeGluFeedForward::take(weights, &format!("{tb}.ff"))?,
            proj_out: LinearWeights::take(weights, &format!("{prefix}.proj_out"), true)?,
        })
    }

    fn forward(&self, x: &Array, audio_ctx: &Array) -> Result<Array> {
        let s = x.shape();
        let (b, f, h, w, c) = (s[0], s[1], s[2], s[3], s[4]);
        let flat = x.reshape(&[b * f, h, w, c])?;
        let y = self
            .proj_in
            .forward(&self.norm.forward_4d(&flat)?.reshape(&[b * f, h * w, c])?)?;

        let y = y.add(&self.attn1.forward(&self.norm1.forward(&y)?, None)?)?;

        // audio_ctx: [B, F, S, 384] -> [B*F, S, 384]
        let acs = audio_ctx.shape();
        let enc = audio_ctx.reshape(&[acs[0] * acs[1], acs[2], acs[3]])?;
        let y = y.add(&self.attn2.forward(&self.norm2.forward(&y)?, Some(&enc))?)?;

        let y = y.add(&self.ff.forward(&self.norm3.forward(&y)?)?)?;
        let y = self.proj_out.forward(&y)?.reshape(&[b, f, h, w, c])?;
        Ok(y.add(x)?)
    }
}

#[derive(Debug)]
struct VersatileTemporalAttention {
    attn: MultiHeadAttention,
    pe_f16: Array,
}

impl VersatileTemporalAttention {
    fn take(weights: &mut HashMap<String, Array>, prefix: &str, ch: i32) -> Result<Self> {
        let attn = MultiHeadAttention::take(weights, prefix, ch)?;
        let pe_key = format!("{prefix}.pos_encoder.pe");
        // Strictly FP16 positional encoding to prevent silent ~3x FP32 upcast slowdown!
        let pe_f16 = match weights.remove(&pe_key) {
            Some(arr) => ensure_f16(&arr)?,
            None => build_sinusoidal_pe_f16(24, ch as usize)?,
        };
        Ok(Self { attn, pe_f16 })
    }

    fn forward(&self, x: &Array, b: i32, f: i32) -> Result<Array> {
        // x: [B*F, S, C] -> [B*S, F, C]
        let s = x.shape()[1];
        let c = x.shape()[2];
        let mut t = x
            .reshape(&[b, f, s, c])?
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b * s, f, c])?;
        let pe = self.pe_f16.index((.., ..f, ..));
        t = t.add(&pe)?;
        let out = self.attn.forward(&t, None)?;
        // [B*S, F, C] -> [B*F, S, C]
        Ok(out
            .reshape(&[b, s, f, c])?
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b * f, s, c])?)
    }
}

#[derive(Debug)]
struct VanillaTemporalModule {
    norm: GroupNormWeights,
    proj_in: LinearWeights,
    norm0: LayerNormWeights,
    attn0: VersatileTemporalAttention,
    norm1: LayerNormWeights,
    attn1: VersatileTemporalAttention,
    ff_norm: LayerNormWeights,
    ff: GeGluFeedForward,
    proj_out: LinearWeights,
}

impl VanillaTemporalModule {
    fn take(weights: &mut HashMap<String, Array>, prefix: &str, ch: i32) -> Result<Self> {
        let tt = format!("{prefix}.temporal_transformer");
        let tb = format!("{tt}.transformer_blocks.0");
        Ok(Self {
            norm: GroupNormWeights::take(weights, &format!("{tt}.norm"))?,
            proj_in: LinearWeights::take(weights, &format!("{tt}.proj_in"), true)?,
            norm0: LayerNormWeights::take(weights, &format!("{tb}.norms.0"))?,
            attn0: VersatileTemporalAttention::take(
                weights,
                &format!("{tb}.attention_blocks.0"),
                ch,
            )?,
            norm1: LayerNormWeights::take(weights, &format!("{tb}.norms.1"))?,
            attn1: VersatileTemporalAttention::take(
                weights,
                &format!("{tb}.attention_blocks.1"),
                ch,
            )?,
            ff_norm: LayerNormWeights::take(weights, &format!("{tb}.ff_norm"))?,
            ff: GeGluFeedForward::take(weights, &format!("{tb}.ff"))?,
            proj_out: LinearWeights::take(weights, &format!("{tt}.proj_out"), true)?,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let s = x.shape();
        let (b, f, h, w, c) = (s[0], s[1], s[2], s[3], s[4]);
        let flat = x.reshape(&[b * f, h, w, c])?;
        let y = self
            .proj_in
            .forward(&self.norm.forward_4d(&flat)?.reshape(&[b * f, h * w, c])?)?;

        let y = y.add(&self.attn0.forward(&self.norm0.forward(&y)?, b, f)?)?;
        let y = y.add(&self.attn1.forward(&self.norm1.forward(&y)?, b, f)?)?;
        let y = y.add(&self.ff.forward(&self.ff_norm.forward(&y)?)?)?;

        let y = self.proj_out.forward(&y)?.reshape(&[b, f, h, w, c])?;
        Ok(y.add(x)?)
    }
}

#[derive(Debug)]
struct DownBlock3d {
    resnets: Vec<ResnetBlock3d>,
    attentions: Option<Vec<Transformer3dModel>>,
    motion_modules: Vec<VanillaTemporalModule>,
    downsample: Option<Conv2dWeights>,
}

impl DownBlock3d {
    fn take(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        in_ch: i32,
        out_ch: i32,
        has_cross: bool,
        has_downsample: bool,
    ) -> Result<Self> {
        let mut resnets = Vec::with_capacity(LAYERS_PER_BLOCK);
        let mut motion_modules = Vec::with_capacity(LAYERS_PER_BLOCK);
        for i in 0..LAYERS_PER_BLOCK {
            let has_shortcut = i == 0 && in_ch != out_ch;
            resnets.push(ResnetBlock3d::take(
                weights,
                &format!("{prefix}.resnets.{i}"),
                has_shortcut,
            )?);
            motion_modules.push(VanillaTemporalModule::take(
                weights,
                &format!("{prefix}.motion_modules.{i}"),
                out_ch,
            )?);
        }
        let attentions = if has_cross {
            let mut list = Vec::with_capacity(LAYERS_PER_BLOCK);
            for i in 0..LAYERS_PER_BLOCK {
                list.push(Transformer3dModel::take(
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
                &format!("{prefix}.downsample.conv"),
            )?)
        } else {
            None
        };
        Ok(Self {
            resnets,
            attentions,
            motion_modules,
            downsample,
        })
    }

    fn forward_layer(
        &self,
        i: usize,
        mut x: Array,
        temb_silu: &Array,
        audio_ctx: &Array,
    ) -> Result<Array> {
        x = self.resnets[i].forward(&x, temb_silu)?;
        if let Some(attns) = &self.attentions {
            x = attns[i].forward(&x, audio_ctx)?;
        }
        self.motion_modules[i].forward(&x)
    }

    fn forward(
        &self,
        mut x: Array,
        temb_silu: &Array,
        audio_ctx: &Array,
        skips: &mut Vec<Array>,
    ) -> Result<Array> {
        for i in 0..self.resnets.len() {
            x = self.forward_layer(i, x, temb_silu, audio_ctx)?;
            skips.push(x.clone());
        }
        if let Some(ds) = &self.downsample {
            x = ds.forward_5d_stride2_same(&x)?;
            skips.push(x.clone());
        }
        Ok(x)
    }
}

#[derive(Debug)]
struct UpBlock3d {
    resnets: Vec<ResnetBlock3d>,
    attentions: Option<Vec<Transformer3dModel>>,
    motion_modules: Vec<VanillaTemporalModule>,
    upsample: Option<Conv2dWeights>,
}

impl UpBlock3d {
    fn take(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        out_ch: i32,
        has_cross: bool,
        has_upsample: bool,
    ) -> Result<Self> {
        let n_layers = LAYERS_PER_BLOCK + 1;
        let mut resnets = Vec::with_capacity(n_layers);
        let mut motion_modules = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            resnets.push(ResnetBlock3d::take(
                weights,
                &format!("{prefix}.resnets.{i}"),
                true,
            )?);
            motion_modules.push(VanillaTemporalModule::take(
                weights,
                &format!("{prefix}.motion_modules.{i}"),
                out_ch,
            )?);
        }
        let attentions = if has_cross {
            let mut list = Vec::with_capacity(n_layers);
            for i in 0..n_layers {
                list.push(Transformer3dModel::take(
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
                &format!("{prefix}.upsample.conv"),
            )?)
        } else {
            None
        };
        Ok(Self {
            resnets,
            attentions,
            motion_modules,
            upsample,
        })
    }

    fn forward_layer(
        &self,
        i: usize,
        x: &Array,
        skip: &Array,
        temb_silu: &Array,
        audio_ctx: &Array,
    ) -> Result<Array> {
        let mut h = concatenate(&[x, skip], -1)?;
        h = self.resnets[i].forward(&h, temb_silu)?;
        if let Some(attns) = &self.attentions {
            h = attns[i].forward(&h, audio_ctx)?;
        }
        self.motion_modules[i].forward(&h)
    }

    fn forward(
        &self,
        mut x: Array,
        skips: &mut Vec<Array>,
        temb_silu: &Array,
        audio_ctx: &Array,
    ) -> Result<Array> {
        for i in 0..self.resnets.len() {
            let skip = skips.pop().ok_or_else(|| LatentSyncError::InvalidInput {
                reason: "3D UNet skip stack underflow".to_owned(),
            })?;
            x = self.forward_layer(i, &x, &skip, temb_silu, audio_ctx)?;
        }
        if let Some(us) = &self.upsample {
            let s = x.shape();
            let (b, f, h, w, c) = (s[0], s[1], s[2], s[3], s[4]);
            let expanded = x
                .reshape(&[b * f, h, w, c])?
                .index((.., .., NewAxis, .., NewAxis, ..));
            let up = broadcast_to(&expanded, &[b * f, h, 2, w, 2, c])?.reshape(&[
                b,
                f,
                h * 2,
                w * 2,
                c,
            ])?;
            x = us.forward_5d_same(&up)?;
        }
        Ok(x)
    }
}

#[derive(Debug)]
struct MidBlock3d {
    resnet0: ResnetBlock3d,
    attention: Transformer3dModel,
    resnet1: ResnetBlock3d,
}

impl MidBlock3d {
    fn take(weights: &mut HashMap<String, Array>, ch: i32) -> Result<Self> {
        Ok(Self {
            resnet0: ResnetBlock3d::take(weights, "mid_block.resnet_0", false)?,
            attention: Transformer3dModel::take(weights, "mid_block.attention", ch)?,
            resnet1: ResnetBlock3d::take(weights, "mid_block.resnet_1", false)?,
        })
    }

    fn forward(&self, x: &Array, temb_silu: &Array, audio_ctx: &Array) -> Result<Array> {
        let x = self.resnet0.forward(x, temb_silu)?;
        let x = self.attention.forward(&x, audio_ctx)?;
        self.resnet1.forward(&x, temb_silu)
    }
}

/// Cached deep-trunk U-Net feature (`cache_branch_id = 0`) reused across adjacent diffusion
/// denoising steps by DeepCache (`LatentSync/scripts/inference.py` `--enable_deepcache`).
#[derive(Debug, Clone)]
pub struct DeepCacheState {
    /// Output of `up_blocks[3]` layer 0 (`[B, F, 64, 64, 320]` FP16), directly feeding
    /// `up_blocks[3]` layers 1 and 2 on cached steps.
    pub branch0: Array,
}

/// LatentSync 1.6 13-channel 3D U-Net (`UNet3DConditionModel`) running in strict FP16 NHWC.
#[derive(Debug)]
pub struct LatentSyncUnet3d {
    conv_in: Conv2dWeights,
    time_l0: LinearWeights,
    time_l2: LinearWeights,
    down_blocks: Vec<DownBlock3d>,
    mid_block: MidBlock3d,
    up_blocks: Vec<UpBlock3d>,
    conv_norm_out: GroupNormWeights,
    conv_out: Conv2dWeights,
    timestep_freqs: Vec<f32>,
    load_stats: LoadStats,
}

impl LatentSyncUnet3d {
    /// Loads `latentsync_unet_mlx.safetensors` in strict FP16 with L0 `head_dim 40 -> 64`
    /// pre-alignment enabled by default.
    ///
    /// # Errors
    ///
    /// Returns [`LatentSyncError::Loader`] or [`LatentSyncError::MissingWeight`] on failure.
    pub fn from_safetensors(path: &Path) -> Result<Self> {
        Self::from_safetensors_with_options(path, true)
    }

    /// Loads `latentsync_unet_mlx.safetensors` with explicit control over L0 pre-alignment.
    ///
    /// # Errors
    ///
    /// Returns [`LatentSyncError::Loader`] or [`LatentSyncError::MissingWeight`] on failure.
    pub fn from_safetensors_with_options(path: &Path, prealign_l0: bool) -> Result<Self> {
        let (mut weights, load_stats) = load_mlx_safetensors_fp16(path, prealign_l0)?;
        let conv_in = Conv2dWeights::take(&mut weights, "conv_in")?;
        let time_l0 = LinearWeights::take(&mut weights, "time_embedding.layers.0", true)?;
        let time_l2 = LinearWeights::take(&mut weights, "time_embedding.layers.2", true)?;

        let mut down_blocks = Vec::with_capacity(4);
        let mut in_ch = BLOCK_OUT_CHANNELS[0];
        for (i, &out_ch) in BLOCK_OUT_CHANNELS.iter().enumerate() {
            down_blocks.push(DownBlock3d::take(
                &mut weights,
                &format!("down_blocks.{i}"),
                in_ch,
                out_ch,
                i < 3,
                i < 3,
            )?);
            in_ch = out_ch;
        }
        let mid_block = MidBlock3d::take(&mut weights, 1280)?;

        let rev = [1280, 1280, 640, 320];
        let mut up_blocks = Vec::with_capacity(4);
        for (i, &out_ch) in rev.iter().enumerate() {
            up_blocks.push(UpBlock3d::take(
                &mut weights,
                &format!("up_blocks.{i}"),
                out_ch,
                i > 0,
                i < 3,
            )?);
        }
        let conv_norm_out = GroupNormWeights::take(&mut weights, "conv_norm_out")?;
        let conv_out = Conv2dWeights::take(&mut weights, "conv_out")?;

        // Sinusoidal frequencies matching MLX `SinusoidalPositionalEncoding(320, cos_first=True)`.
        let half = 160_usize;
        let log_max = 10_000.0_f64.ln();
        let timestep_freqs: Vec<f32> = (0..half)
            .map(|i| (-log_max * (i as f64) / (half as f64)).exp() as f32)
            .collect();

        debug!(
            tensors = load_stats.tensor_count,
            cast_f16 = load_stats.cast_to_fp16_count,
            l0_padded = load_stats.l0_prealigned_count,
            "loaded LatentSync 1.6 3D U-Net"
        );

        Ok(Self {
            conv_in,
            time_l0,
            time_l2,
            down_blocks,
            mid_block,
            up_blocks,
            conv_norm_out,
            conv_out,
            timestep_freqs,
            load_stats,
        })
    }

    /// Returns weight-loading statistics (FP32->FP16 casts and L0 pre-aligned tensors).
    #[must_use]
    pub const fn load_stats(&self) -> &LoadStats {
        &self.load_stats
    }

    /// Runs one denoising U-Net forward pass on 5D NHWC input `[B, F, H, W, 13]` at scalar
    /// diffusion timestep `timestep` with Whisper audio conditioning `[B, F, 50, 384]`,
    /// returning predicted noise `[B, F, H, W, 4]` in FP16.
    ///
    /// # Errors
    ///
    /// Returns [`LatentSyncError::InvalidInput`] on shape mismatch or propagates MLX errors.
    pub fn forward_5d(
        &self,
        latent_5d: &Array,
        timestep: usize,
        audio_ctx: &Array,
    ) -> Result<Array> {
        let mut unused_cache = None;
        self.forward_5d_deepcache(latent_5d, timestep, audio_ctx, &mut unused_cache, false)
    }

    /// Runs one denoising U-Net pass with optional DeepCache (`cache_branch_id = 0`) reuse.
    ///
    /// - When `reuse_cache` is `false` (or `cache` is empty / incompatible), executes the full 3D
    ///   U-Net and stores the `up_blocks[3]` layer-0 output (`[B, F, 64, 64, 320]`) in `cache`.
    /// - When `reuse_cache` is `true` and a valid cache entry exists (automatically slicing the
    ///   conditional `B=1` branch if `cache` was populated at `B=2` under Dynamic CFG), skips
    ///   `down_blocks[0]` layer 1 + downsample, `down_blocks[1..4]`, `mid_block`,
    ///   `up_blocks[0..3]`, and `up_blocks[3]` layer 0 (~75% of total U-Net FLOPs), running only
    ///   the shallow L0 entry/exit blocks.
    ///
    /// # Errors
    ///
    /// Returns [`LatentSyncError::InvalidInput`] on shape mismatch or propagates MLX errors.
    pub fn forward_5d_deepcache(
        &self,
        latent_5d: &Array,
        timestep: usize,
        audio_ctx: &Array,
        cache: &mut Option<DeepCacheState>,
        reuse_cache: bool,
    ) -> Result<Array> {
        let s = latent_5d.shape();
        let acs = audio_ctx.shape();
        if s.len() != 5 || s[4] != 13 {
            return Err(LatentSyncError::InvalidInput {
                reason: format!("expected [B, F, H, W, 13] 5D input, got {s:?}"),
            });
        }
        if acs.len() != 4 || acs[0] != s[0] || acs[1] != s[1] || acs[3] != 384 {
            return Err(LatentSyncError::InvalidInput {
                reason: format!("expected [B, F, S, 384] audio context, got {acs:?}"),
            });
        }

        let x_in = ensure_f16(latent_5d)?;
        let ctx = ensure_f16(audio_ctx)?;

        // Compute sinusoidal timestep embedding [1, 320] (cos first, then sin) in FP16.
        let tf = timestep as f32;
        let mut emb = Vec::with_capacity(320);
        for &freq in &self.timestep_freqs {
            emb.push((tf * freq).cos());
        }
        for &freq in &self.timestep_freqs {
            emb.push((tf * freq).sin());
        }
        let t_arr = Array::from_slice(&emb, &[1, 320]).as_dtype(Dtype::Float16)?;
        let temb = self
            .time_l2
            .forward(&silu(&self.time_l0.forward(&t_arr)?)?)?;
        let temb_silu = silu(&temb)?;

        // Shallow entry: conv_in + down_blocks[0].layer[0] always run fresh.
        let s0 = self.conv_in.forward_5d_same(&x_in)?;
        let s1 = self.down_blocks[0].forward_layer(0, s0.clone(), &temb_silu, &ctx)?;

        // Check if we can reuse the cached deep-trunk feature (branch_id = 0).
        let cached_h = if reuse_cache {
            cache.as_ref().and_then(|st| {
                let cs = st.branch0.shape();
                if cs.len() == 5 && cs[1] == s[1] && cs[2] == s[2] && cs[3] == s[3] {
                    if cs[0] == s[0] {
                        Some(st.branch0.clone())
                    } else if cs[0] == 2 && s[0] == 1 {
                        // Dynamic CFG transition (B=2 -> B=1): reuse the conditional branch!
                        Some(st.branch0.index((1..2, .., .., .., ..)))
                    } else {
                        None
                    }
                } else {
                    None
                }
            })
        } else {
            None
        };

        let mut x = if let Some(h_cached) = cached_h {
            h_cached
        } else {
            // Full deep trunk: down_blocks[0].layer[1] + ds -> down[1..4] -> mid -> up[0..3]
            // -> up[3].layer[0].
            let mut skips = Vec::with_capacity(12);
            skips.push(s0.clone());
            skips.push(s1.clone());

            let mut h = self.down_blocks[0].forward_layer(1, s1.clone(), &temb_silu, &ctx)?;
            skips.push(h.clone());
            if let Some(ds) = &self.down_blocks[0].downsample {
                h = ds.forward_5d_stride2_same(&h)?;
                skips.push(h.clone());
            }
            for down in &self.down_blocks[1..] {
                h = down.forward(h, &temb_silu, &ctx, &mut skips)?;
            }
            h = self.mid_block.forward(&h, &temb_silu, &ctx)?;
            for up in &self.up_blocks[..3] {
                h = up.forward(h, &mut skips, &temb_silu, &ctx)?;
            }
            let skip_up3_0 = skips.pop().ok_or_else(|| LatentSyncError::InvalidInput {
                reason: "3D UNet skip stack underflow at up_blocks[3].0".to_owned(),
            })?;
            let h_branch0 =
                self.up_blocks[3].forward_layer(0, &h, &skip_up3_0, &temb_silu, &ctx)?;
            *cache = Some(DeepCacheState {
                branch0: h_branch0.clone(),
            });
            h_branch0
        };

        // Shallow exit: up_blocks[3].layer[1..3] + conv_norm_out + conv_out always run fresh.
        x = self.up_blocks[3].forward_layer(1, &x, &s1, &temb_silu, &ctx)?;
        x = self.up_blocks[3].forward_layer(2, &x, &s0, &temb_silu, &ctx)?;

        let h = self.conv_norm_out.forward_5d_silu(&x)?;
        self.conv_out.forward_5d_same(&h)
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
        .ok_or_else(|| LatentSyncError::MissingWeight {
            key: key.to_owned(),
        })
}

fn build_sinusoidal_pe_f16(max_len: usize, dim: usize) -> Result<Array> {
    let mut data = vec![0.0_f32; max_len * dim];
    let log_base = -(10_000.0_f64.ln()) / (dim as f64);
    for pos in 0..max_len {
        let row = pos * dim;
        for i in (0..dim).step_by(2) {
            let div = ((i as f64) * log_base).exp();
            let angle = (pos as f64) * div;
            data[row + i] = angle.sin() as f32;
            data[row + i + 1] = angle.cos() as f32;
        }
    }
    Ok(Array::from_slice(&data, &[1, max_len as i32, dim as i32]).as_dtype(Dtype::Float16)?)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use half::f16;

    use super::*;

    #[test]
    #[ignore = "requires local latentsync_unet_mlx.safetensors"]
    fn test_should_match_prealigned_and_unaligned_3d_unet_forward_in_fp16() {
        let path = PathBuf::from(
            "/Users/tchen/.gemini/antigravity-cli/brain/2e07334a-f6e3-4fc6-bf23-e7d6b8fe1546/\
             scratch/ab_test/weights/latentsync-1.6/latentsync_unet_mlx.safetensors",
        );
        let unet_pad = LatentSyncUnet3d::from_safetensors_with_options(&path, true).unwrap();
        let unet_raw = LatentSyncUnet3d::from_safetensors_with_options(&path, false).unwrap();
        assert_eq!(unet_pad.load_stats().l0_prealigned_count, 20);
        assert_eq!(unet_raw.load_stats().l0_prealigned_count, 0);

        let lat_data: Vec<f16> = (0..(2 * 32 * 32 * 13))
            .map(|i| f16::from_f32(((i % 23) as f32 - 11.0) * 0.05))
            .collect();
        let aud_data: Vec<f16> = (0..(2 * 50 * 384))
            .map(|i| f16::from_f32(((i % 17) as f32 - 8.0) * 0.04))
            .collect();
        let lat = Array::from_slice(&lat_data, &[1, 2, 32, 32, 13]);
        let aud = Array::from_slice(&aud_data, &[1, 2, 50, 384]);

        let y_pad = unet_pad.forward_5d(&lat, 500, &aud).unwrap();
        let y_raw = unet_raw.forward_5d(&lat, 500, &aud).unwrap();
        y_pad.eval().unwrap();
        y_raw.eval().unwrap();
        assert_eq!(y_pad.shape(), &[1, 2, 32, 32, 4]);

        let diff = y_pad
            .as_dtype(Dtype::Float32)
            .unwrap()
            .subtract(y_raw.as_dtype(Dtype::Float32).unwrap())
            .unwrap()
            .abs()
            .unwrap();
        let max_err = diff.max(false).unwrap();
        let mean_err = diff.mean(false).unwrap();
        max_err.eval().unwrap();
        mean_err.eval().unwrap();
        let max_v = max_err.item_exact::<f32>();
        let mean_v = mean_err.item_exact::<f32>();
        assert!(
            max_v < 1.5e-2 && mean_v < 1e-3,
            "L0 pre-aligned vs unaligned 3D UNet diff: max={max_v}, mean={mean_v}"
        );

        // Compare against Python `latentsync-mlx` golden reference values at t=500:
        let y32 = y_pad.as_dtype(Dtype::Float32).unwrap();
        y32.eval().unwrap();
        let s = y32.as_slice::<f32>();
        let got0 = [s[0], s[1], s[2], s[3]];
        let off1 = (32 * 32 + 15 * 32 + 15) * 4;
        let got1 = [s[off1], s[off1 + 1], s[off1 + 2], s[off1 + 3]];
        let exp0 = [-0.8959961_f32, -0.6894531, -0.578125, -0.7285156];
        let exp1 = [0.04632568_f32, 0.359375, 0.21948242, 0.44921875];
        for (a, b) in got0.iter().zip(exp0.iter()) {
            assert!((a - b).abs() < 2e-2, "got0={got0:?} vs exp0={exp0:?}");
        }
        for (a, b) in got1.iter().zip(exp1.iter()) {
            assert!((a - b).abs() < 2e-2, "got1={got1:?} vs exp1={exp1:?}");
        }
    }
}
