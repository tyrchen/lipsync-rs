//! 4-layer Whisper-tiny Audio Encoder (MLX FP16) returning all 5 stacked hidden states.
//!
//! Mirrors `mlx-community/MuseTalk-1.5-fp16/whisper_encoder.safetensors` (`67` tensors,
//! `8.21M` params, `d_model=384`, `n_heads=6`, `ffn=1536`).

use std::{collections::HashMap, path::Path};

use lipsync_rs_loader::load_mlx_safetensors_fp16;
use mlx_rs::{Array, Dtype, fast, nn, ops, ops::indexing::IndexOp};
use tracing::debug;

use crate::{
    error::{AudioError, Result},
    mel::{N_SAMPLES, log_mel_spectrogram, log_mel_spectrogram_zero_padded_mel},
};

const D_MODEL: i32 = 384;
const N_HEADS: i32 = 6;
const HEAD_DIM: i32 = D_MODEL / N_HEADS; // 64
const N_LAYERS: usize = 4;

#[derive(Debug)]
struct LinearW {
    weight_t: Array,
    bias: Option<Array>,
}

impl LinearW {
    fn from_map(map: &HashMap<String, Array>, prefix: &str, has_bias: bool) -> Result<Self> {
        let w_key = format!("{prefix}.weight");
        let w = map.get(&w_key).ok_or(AudioError::MissingWeight(w_key))?;
        let weight_t = w.transpose_axes(&[1, 0])?;
        let bias = if has_bias {
            let b_key = format!("{prefix}.bias");
            Some(
                map.get(&b_key)
                    .ok_or(AudioError::MissingWeight(b_key))?
                    .clone(),
            )
        } else {
            None
        };
        Ok(Self { weight_t, bias })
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
struct LayerNormW {
    weight: Array,
    bias: Array,
}

impl LayerNormW {
    fn from_map(map: &HashMap<String, Array>, prefix: &str) -> Result<Self> {
        let wk = format!("{prefix}.weight");
        let bk = format!("{prefix}.bias");
        let weight = map.get(&wk).ok_or(AudioError::MissingWeight(wk))?.clone();
        let bias = map.get(&bk).ok_or(AudioError::MissingWeight(bk))?.clone();
        Ok(Self { weight, bias })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        Ok(fast::layer_norm(
            x,
            Some(&self.weight),
            Some(&self.bias),
            1e-5,
        )?)
    }
}

#[derive(Debug)]
struct EncoderLayer {
    self_attn_ln: LayerNormW,
    q_proj: LinearW,
    k_proj: LinearW,
    v_proj: LinearW,
    out_proj: LinearW,
    final_ln: LayerNormW,
    fc1: LinearW,
    fc2: LinearW,
}

impl EncoderLayer {
    fn from_map(map: &HashMap<String, Array>, idx: usize) -> Result<Self> {
        let p = format!("layers.{idx}");
        Ok(Self {
            self_attn_ln: LayerNormW::from_map(map, &format!("{p}.self_attn_layer_norm"))?,
            q_proj: LinearW::from_map(map, &format!("{p}.self_attn.q_proj"), true)?,
            k_proj: LinearW::from_map(map, &format!("{p}.self_attn.k_proj"), false)?,
            v_proj: LinearW::from_map(map, &format!("{p}.self_attn.v_proj"), true)?,
            out_proj: LinearW::from_map(map, &format!("{p}.self_attn.out_proj"), true)?,
            final_ln: LayerNormW::from_map(map, &format!("{p}.final_layer_norm"))?,
            fc1: LinearW::from_map(map, &format!("{p}.fc1"), true)?,
            fc2: LinearW::from_map(map, &format!("{p}.fc2"), true)?,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let h = self.self_attn_ln.forward(x)?;
        let shape = h.shape();
        let (b, seq) = (shape[0], shape[1]);

        let split = |t: Array| -> Result<Array> {
            Ok(t.reshape(&[b, seq, N_HEADS, HEAD_DIM])?
                .transpose_axes(&[0, 2, 1, 3])?)
        };
        let q = split(self.q_proj.forward(&h)?)?;
        let k = split(self.k_proj.forward(&h)?)?;
        let v = split(self.v_proj.forward(&h)?)?;

        let scale = (HEAD_DIM as f32).powf(-0.5);
        let attn = fast::scaled_dot_product_attention(&q, &k, &v, scale, None, None)?;
        let merged = attn
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b, seq, D_MODEL])?;
        let x = x.add(&self.out_proj.forward(&merged)?)?;

        let ffn_in = self.final_ln.forward(&x)?;
        let ffn_hid = nn::gelu(&self.fc1.forward(&ffn_in)?)?;
        Ok(x.add(&self.fc2.forward(&ffn_hid)?)?)
    }
}

/// Shared Apple Silicon MLX Whisper-tiny Audio Encoder (`FP16`).
#[derive(Debug)]
pub struct WhisperEncoder {
    conv1_w: Array,
    conv1_b: Array,
    conv2_w: Array,
    conv2_b: Array,
    embed_positions: Array,
    layers: Vec<EncoderLayer>,
    layer_norm: LayerNormW,
}

impl WhisperEncoder {
    /// Loads `whisper_encoder.safetensors` into FP16 MLX GPU memory.
    ///
    /// # Errors
    ///
    /// Returns [`AudioError::Loader`] or [`AudioError::MissingWeight`] on I/O or schema mismatch.
    pub fn load(safetensors_path: impl AsRef<Path>) -> Result<Self> {
        let (map, stats) = load_mlx_safetensors_fp16(safetensors_path, false)?;
        let get = |k: &str| -> Result<Array> {
            map.get(k)
                .cloned()
                .ok_or_else(|| AudioError::MissingWeight(k.to_owned()))
        };

        let conv1_w = get("conv1.weight")?;
        let conv1_b = get("conv1.bias")?;
        let conv2_w = get("conv2.weight")?;
        let conv2_b = get("conv2.bias")?;
        let embed_positions = get("embed_positions.weight")?;
        let layer_norm = LayerNormW::from_map(&map, "layer_norm")?;

        let mut layers = Vec::with_capacity(N_LAYERS);
        for i in 0..N_LAYERS {
            layers.push(EncoderLayer::from_map(&map, i)?);
        }

        debug!(
            tensors = stats.tensor_count,
            "loaded shared Whisper-tiny audio encoder (FP16)"
        );

        Ok(Self {
            conv1_w,
            conv1_b,
            conv2_w,
            conv2_b,
            embed_positions,
            layers,
            layer_norm,
        })
    }

    /// Encodes a `(B, 80, 3000)` log-mel spectrogram into 5 stacked hidden states `(B, 1500, 5,
    /// 384)`.
    ///
    /// # Errors
    ///
    /// Propagates any [`mlx_rs::error::Exception`] from MLX ops.
    pub fn encode_mel(&self, mel_bcl: &Array) -> Result<Array> {
        self.encode_mel_inner(mel_bcl, true)
    }

    fn encode_mel_inner(&self, mel_bcl: &Array, apply_final_ln: bool) -> Result<Array> {
        // (B, 80, 3000) -> NLC (B, 3000, 80) in FP16
        let x = mel_bcl
            .transpose_axes(&[0, 2, 1])?
            .as_dtype(Dtype::Float16)?;
        let x = ops::conv1d(&x, &self.conv1_w, 1, 1, 1, 1)?.add(&self.conv1_b)?;
        let x = nn::gelu(&x)?;
        let x = ops::conv1d(&x, &self.conv2_w, 2, 1, 1, 1)?.add(&self.conv2_b)?;
        let x = nn::gelu(&x)?;

        let seq = x.shape()[1];
        let pos = self.embed_positions.index((..seq, ..));
        let mut x = x.add(&pos)?;

        let mut states = Vec::with_capacity(N_LAYERS + 1);
        for layer in &self.layers {
            states.push(x.clone());
            x = layer.forward(&x)?;
        }
        if apply_final_ln {
            states.push(self.layer_norm.forward(&x)?);
        } else {
            states.push(x);
        }

        let refs: Vec<&Array> = states.iter().collect();
        Ok(ops::stack(&refs, 2)?)
    }

    /// Encodes an arbitrary-length 16 kHz mono audio buffer into `(1, total_seq, 5, 384)`
    /// by chunking into 30-second Whisper windows (HF / MuseTalk 1.5 convention with final
    /// `layer_norm` on layer 4).
    ///
    /// # Errors
    ///
    /// Returns [`AudioError::InvalidAudio`] if `samples_16k` is empty, or propagates MLX errors.
    pub fn encode_pcm_16k(&self, samples_16k: &[f32]) -> Result<Array> {
        self.encode_pcm_16k_inner(samples_16k, true)
    }

    /// Encodes an arbitrary-length 16 kHz mono audio buffer into `(1, total_seq, 5, 384)`
    /// WITHOUT `ln_post` on layer 4, matching `LatentSync/latentsync/whisper/whisper/model.py`
    /// (`include_embeddings = True`).
    ///
    /// # Errors
    ///
    /// Returns [`AudioError::InvalidAudio`] if `samples_16k` is empty, or propagates MLX errors.
    pub fn encode_pcm_16k_raw_last(&self, samples_16k: &[f32]) -> Result<Array> {
        self.encode_pcm_16k_inner(samples_16k, false)
    }

    fn encode_pcm_16k_inner(&self, samples_16k: &[f32], apply_final_ln: bool) -> Result<Array> {
        if samples_16k.is_empty() {
            return Err(AudioError::InvalidAudio(
                "empty 16 kHz PCM slice".to_owned(),
            ));
        }
        let mut seg_outputs = Vec::new();
        for chunk in samples_16k.chunks(N_SAMPLES) {
            let mel = if apply_final_ln {
                log_mel_spectrogram(chunk)?
            } else {
                log_mel_spectrogram_zero_padded_mel(chunk)?
            };
            let hidden = self.encode_mel_inner(&mel, apply_final_ln)?;
            hidden.eval()?;
            seg_outputs.push(hidden);
        }
        if seg_outputs.len() == 1 {
            seg_outputs
                .into_iter()
                .next()
                .ok_or_else(|| AudioError::InvalidAudio("no segments produced".to_owned()))
        } else {
            let refs: Vec<&Array> = seg_outputs.iter().collect();
            Ok(ops::concatenate(&refs, 1)?)
        }
    }
}
