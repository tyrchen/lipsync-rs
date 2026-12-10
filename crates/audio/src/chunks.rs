//! Per-frame Whisper feature window slicing for MuseTalk 1.5 and LatentSync 1.6.

use mlx_rs::{Array, Dtype, ops, ops::indexing::IndexOp};

use crate::{
    error::{AudioError, Result},
    mel::WHISPER_SAMPLE_RATE,
};

const AUDIO_FPS: f64 = 50.0;

/// Builds MuseTalk 1.5 sinusoidal positional encoding `(1, seq_len, d_model)` in FP32.
fn sinusoidal_pe(seq_len: usize, d_model: usize) -> Array {
    let mut data = vec![0.0_f32; seq_len * d_model];
    let log_base = -(10_000.0_f64.ln()) / (d_model as f64);
    for pos in 0..seq_len {
        let base = pos * d_model;
        for i in (0..d_model).step_by(2) {
            let div = ((i as f64) * log_base).exp();
            let angle = (pos as f64) * div;
            data[base + i] = angle.sin() as f32;
            data[base + i + 1] = angle.cos() as f32;
        }
    }
    Array::from_slice(&data, &[1, seq_len as i32, d_model as i32])
}

/// Applies MuseTalk 1.5 sinusoidal positional encoding to `(B, seq, 384)` audio chunks.
///
/// # Errors
///
/// Propagates any MLX array exception.
pub fn apply_musetalk_pe(chunks: &Array) -> Result<Array> {
    let shape = chunks.shape();
    if shape.len() != 3 {
        return Err(AudioError::InvalidAudio(format!(
            "expected 3-D audio chunks (B, S, D), got {shape:?}"
        )));
    }
    let pe = sinusoidal_pe(shape[1] as usize, shape[2] as usize).as_dtype(chunks.dtype())?;
    Ok(chunks.add(&pe)?)
}

/// Slices `(1, total_seq, 5, 384)` stacked Whisper states into MuseTalk 1.5 per-frame
/// `(num_frames, 50, 384)` cross-attention conditioning chunks.
///
/// Mirrors `musetalk_mlx/whisper/audio2feature.py::get_whisper_chunk`.
///
/// # Errors
///
/// Returns [`AudioError::InvalidAudio`] if `num_frames == 0` or shapes are malformed.
pub fn slice_musetalk_chunks(
    stacked: &Array,
    num_samples_16k: usize,
    fps: u32,
    pad_left: usize,
    pad_right: usize,
) -> Result<Array> {
    let fps_f = f64::from(fps.max(1));
    let sr_f = f64::from(WHISPER_SAMPLE_RATE);
    let num_frames = ((num_samples_16k as f64 / sr_f) * fps_f).floor() as usize;
    let actual_len = ((num_samples_16k as f64 / sr_f) * AUDIO_FPS).floor() as i32;
    if num_frames == 0 || actual_len <= 0 {
        return Err(AudioError::InvalidAudio(
            "audio clip is too short to produce at least 1 video frame".to_owned(),
        ));
    }

    let feat_len = 2 * (pad_left + pad_right + 1); // 10 for [2, 2]
    let idx_mult = AUDIO_FPS / fps_f;
    let pad_units = idx_mult.ceil() as i32;

    let shape = stacked.shape();
    let n_hidden = shape[2];
    let d_model = shape[3];
    let dtype = stacked.dtype();

    let trimmed = stacked.index((.., ..actual_len.min(shape[1]), .., ..));
    let left_len = pad_units * (pad_left as i32);
    let right_len = pad_units * 3 * (pad_right as i32);
    let zeros_l = Array::zeros::<f32>(&[1, left_len, n_hidden, d_model])?.as_dtype(dtype)?;
    let zeros_r = Array::zeros::<f32>(&[1, right_len, n_hidden, d_model])?.as_dtype(dtype)?;
    let wf = ops::concatenate(&[&zeros_l, &trimmed, &zeros_r], 1)?;

    let mut clips = Vec::with_capacity(num_frames);
    for fi in 0..num_frames {
        let ai = ((fi as f64) * idx_mult).floor() as i32;
        let clip = wf.index((.., ai..ai + (feat_len as i32), .., ..));
        clips.push(clip);
    }
    let refs: Vec<&Array> = clips.iter().collect();
    let prompts = ops::concatenate(&refs, 0)?; // (T, 10, 5, 384)
    Ok(prompts.reshape(&[num_frames as i32, (feat_len as i32) * n_hidden, d_model])?)
}

/// Slices `(1, total_seq, 5, 384)` stacked Whisper states into LatentSync 1.6 per-frame
/// `(num_frames, 50, 384)` conditioning chunks matching `latentsync/whisper/audio2feature.py`.
///
/// # Errors
///
/// Returns [`AudioError::InvalidAudio`] if `num_frames == 0`.
pub fn slice_latentsync_chunks(stacked: &Array, num_samples_16k: usize, fps: u32) -> Result<Array> {
    let fps_f = f64::from(fps.max(1));
    let sr_f = f64::from(WHISPER_SAMPLE_RATE);
    let actual_len = ((num_samples_16k as f64 / sr_f) * AUDIO_FPS).floor() as usize;
    let num_frames = ((num_samples_16k as f64 / sr_f) * fps_f).floor() as usize;
    if num_frames == 0 || actual_len == 0 {
        return Err(AudioError::InvalidAudio(
            "audio clip is too short for LatentSync windowing".to_owned(),
        ));
    }

    let shape = stacked.shape();
    let seq_avail = (shape[1] as usize).min(actual_len);
    let n_hidden = shape[2];
    let d_model = shape[3];
    // (seq_avail, 5, 384)
    let feat = stacked.index((0, ..seq_avail as i32, .., ..));

    let mut frame_tensors = Vec::with_capacity(num_frames);
    for vid_idx in 0..num_frames {
        let mut window_parts = Vec::with_capacity(5);
        for dt in -2_isize..=2_isize {
            let raw_left = (((vid_idx as isize + dt) as f64) * AUDIO_FPS / fps_f) as isize;
            if raw_left < 1 || raw_left > (seq_avail as isize - 1) {
                let clamped = raw_left.clamp(0, seq_avail as isize - 1) as i32;
                let single = feat.index((clamped..clamped + 1, .., ..));
                let rep = ops::concatenate(&[&single, &single], 0)?;
                window_parts.push(rep);
            } else {
                let start = (raw_left - 1) as i32;
                window_parts.push(feat.index((start..start + 2, .., ..)));
            }
        }
        let refs: Vec<&Array> = window_parts.iter().collect();
        let combined = ops::concatenate(&refs, 0)?; // (10, 5, 384)
        let flat = combined.reshape(&[1, 10 * n_hidden, d_model])?;
        frame_tensors.push(flat);
    }

    let refs: Vec<&Array> = frame_tensors.iter().collect();
    let out = ops::concatenate(&refs, 0)?;
    Ok(out.as_dtype(Dtype::Float16)?)
}

/// Applies lip-motion amplitude damping (`lip_intensity` in `0.0..=1.0`, blending toward a
/// neutral silence conditioning `[1, 50, 384]`) and optional symmetric 3-frame temporal
/// smoothing (`[w, 1-2w, w]`) to per-frame Whisper chunks `[T, 50, 384]`.
///
/// # Errors
///
/// Returns [`AudioError::InvalidAudio`] if `chunks` is not 3-D or propagates MLX exceptions.
pub fn damp_and_smooth_audio_chunks(
    chunks: &Array,
    silence_chunk: &Array,
    lip_intensity: f32,
    temporal_smooth: f32,
) -> Result<Array> {
    let shape = chunks.shape();
    if shape.len() != 3 {
        return Err(AudioError::InvalidAudio(format!(
            "expected 3-D audio chunks (T, S, D), got {shape:?}"
        )));
    }
    let dtype = chunks.dtype();
    let mut out = chunks.clone();

    if lip_intensity < 1.0 - 1e-4 {
        let k = lip_intensity.clamp(0.0, 1.0);
        let alpha = Array::from_f32(k).as_dtype(dtype)?;
        let inv = Array::from_f32(1.0 - k).as_dtype(dtype)?;
        let sil = silence_chunk.as_dtype(dtype)?;
        out = out.multiply(&alpha)?.add(&sil.multiply(&inv)?)?;
    }

    let n = shape[0];
    if temporal_smooth > 1e-4 && n >= 3 {
        let w = temporal_smooth.clamp(0.0, 0.45);
        let w_side = Array::from_f32(w).as_dtype(dtype)?;
        let w_mid = Array::from_f32(1.0 - 2.0 * w).as_dtype(dtype)?;
        let first = out.index((0..1, .., ..));
        let last = out.index((n - 1..n, .., ..));
        let prev = ops::concatenate(&[&first, &out.index((..n - 1, .., ..))], 0)?;
        let next = ops::concatenate(&[&out.index((1..n, .., ..)), &last], 0)?;
        out = prev
            .multiply(&w_side)?
            .add(&out.multiply(&w_mid)?)?
            .add(&next.multiply(&w_side)?)?;
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_slice_musetalk_and_latentsync_chunks_to_50x384() {
        // Simulate 1.0s audio (16_000 samples -> 50 audio frames -> 25 video frames @25fps)
        let stacked = Array::zeros::<f32>(&[1, 1500, 5, 384])
            .unwrap()
            .as_dtype(Dtype::Float16)
            .unwrap();

        let mt = slice_musetalk_chunks(&stacked, 16_000, 25, 2, 2).unwrap();
        let mt_pe = apply_musetalk_pe(&mt).unwrap();
        mt_pe.eval().unwrap();
        assert_eq!(mt_pe.shape(), &[25, 50, 384]);

        let ls = slice_latentsync_chunks(&stacked, 16_000, 25).unwrap();
        ls.eval().unwrap();
        assert_eq!(ls.shape(), &[25, 50, 384]);
    }
}
