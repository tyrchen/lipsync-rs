//! MLX 80-bin Whisper Log-Mel spectrogram matching HF `WhisperFeatureExtractor`.

use std::f32::consts::PI;

use mlx_rs::{Array, Dtype, fft::rfft, ops};

use crate::error::Result;

/// Whisper FFT window size (`25 ms` at 16 kHz).
pub const N_FFT: usize = 400;
/// Whisper STFT hop length (`10 ms` at 16 kHz -> 100 Hz mel frames -> 50 Hz encoder tokens).
pub const HOP_LENGTH: usize = 160;
/// Number of Whisper-tiny mel frequency bins.
pub const N_MELS: usize = 80;
/// Whisper sample rate (16 kHz).
pub const WHISPER_SAMPLE_RATE: u32 = 16_000;
/// Number of samples in one 30-second Whisper chunk (`480_000`).
pub const N_SAMPLES: usize = (WHISPER_SAMPLE_RATE as usize) * 30;
/// Number of mel frames per 30-second Whisper chunk (`3000`).
pub const N_FRAMES: usize = N_SAMPLES / HOP_LENGTH;

/// Exact Slaney-normalized HF Whisper `(201, 80)` mel filterbank embedded at compile time.
const MEL_FILTERS_BYTES: &[u8] = include_bytes!("../assets/mel_filters_80.f32le");

fn mel_filters_array() -> Array {
    let floats: Vec<f32> = MEL_FILTERS_BYTES
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    Array::from_slice(&floats, &[201, N_MELS as i32])
}

/// Computes the exact `(1, 80, 3000)` FP32 Log-Mel spectrogram for up to 30 s of 16 kHz audio.
///
/// Mirrors OpenAI Whisper / HF `WhisperFeatureExtractor`: pad-or-trim to `480_000` samples,
/// reflect pad `N_FFT / 2 = 200`, periodic Hann window, `rfft(400)`, power spectrum,
/// Slaney 80-bin mel projection, `log10`, dynamic range clamp `max - 8.0`, `(x + 4.0) / 4.0`.
///
/// # Errors
///
/// Propagates any [`mlx_rs::error::Exception`] from MLX array operations.
pub fn log_mel_spectrogram(samples_16k: &[f32]) -> Result<Array> {
    // 1. Pad or trim to 30s (480,000 samples)
    let mut padded = vec![0.0_f32; N_SAMPLES];
    let copy_len = samples_16k.len().min(N_SAMPLES);
    padded[..copy_len].copy_from_slice(&samples_16k[..copy_len]);
    compute_log_mel_frames(&padded, N_FRAMES)
}

/// Computes the `(1, 80, 3000)` FP32 Log-Mel spectrogram matching LatentSync's
/// `transcribe.py` convention: computes Log-Mel over the real unpadded audio first, then
/// zero-pads the resulting mel spectrogram with `0.0` to `3000` frames (`pad_or_trim(mel, 3000)`).
///
/// # Errors
///
/// Propagates any [`mlx_rs::error::Exception`] from MLX array operations.
pub fn log_mel_spectrogram_zero_padded_mel(samples_16k: &[f32]) -> Result<Array> {
    let clamped = &samples_16k[..samples_16k.len().min(N_SAMPLES)];
    let n_real_frames = (clamped.len() / HOP_LENGTH).clamp(1, N_FRAMES);
    let real_mel = compute_log_mel_frames(clamped, n_real_frames)?;
    if n_real_frames >= N_FRAMES {
        return Ok(real_mel);
    }
    let pad_frames = (N_FRAMES - n_real_frames) as i32;
    let zeros = Array::zeros::<f32>(&[1, N_MELS as i32, pad_frames])?;
    Ok(ops::concatenate(&[&real_mel, &zeros], 2)?)
}

fn compute_log_mel_frames(pcm: &[f32], n_frames: usize) -> Result<Array> {
    // Center=True reflect pad by N_FFT/2 = 200 on both sides (matching torch.stft).
    let pad = N_FFT / 2;
    let len = pcm.len();
    let min_len = ((n_frames - 1) * HOP_LENGTH + N_FFT).saturating_sub(2 * pad);
    let eff_len = len.max(min_len).max(pad + 2);
    let mut base = vec![0.0_f32; eff_len];
    base[..len].copy_from_slice(pcm);

    let mut reflected = Vec::with_capacity(eff_len + 2 * pad);
    for i in (1..=pad).rev() {
        reflected.push(base[i.min(eff_len - 1)]);
    }
    reflected.extend_from_slice(&base);
    for i in 0..pad {
        let idx = eff_len.saturating_sub(2).saturating_sub(i);
        reflected.push(base[idx]);
    }

    // Periodic Hann window & framing -> (n_frames, N_FFT).
    let hann: Vec<f32> = (0..N_FFT)
        .map(|k| 0.5 - 0.5 * (2.0 * PI * (k as f32) / (N_FFT as f32)).cos())
        .collect();
    let mut frames_flat = vec![0.0_f32; n_frames * N_FFT];
    for f in 0..n_frames {
        let src_base = f * HOP_LENGTH;
        let dst_base = f * N_FFT;
        for k in 0..N_FFT {
            frames_flat[dst_base + k] = reflected[src_base + k] * hann[k];
        }
    }

    let frames = Array::from_slice(&frames_flat, &[n_frames as i32, N_FFT as i32]);
    let spec = rfft(&frames, N_FFT as i32, -1)?;
    let mag = ops::abs(&spec)?;
    let power = mag.square()?; // (n_frames, 201)

    let mel_fb = mel_filters_array(); // (201, 80)
    let mel = power.matmul(&mel_fb)?; // (n_frames, 80)
    let clamped = ops::maximum(&mel, Array::from_f32(1e-10))?;
    let log10 = ops::log10(&clamped)?;
    let max_val = log10.max(false)?;
    let floor = max_val.subtract(Array::from_f32(8.0))?;
    let log_clamped = ops::maximum(&log10, &floor)?;
    let norm = log_clamped
        .add(Array::from_f32(4.0))?
        .divide(Array::from_f32(4.0))?;

    // Transpose (n_frames, 80) -> (1, 80, n_frames)
    let mel_bcl = norm
        .transpose_axes(&[1, 0])?
        .reshape(&[1, N_MELS as i32, n_frames as i32])?
        .as_dtype(Dtype::Float32)?;
    Ok(mel_bcl)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_compute_log_mel_shape_and_finite_values() {
        let samples: Vec<f32> = (0..16_000)
            .map(|i| (2.0 * PI * 440.0 * (i as f32) / 16_000.0).sin() * 0.25)
            .collect();
        let mel = log_mel_spectrogram(&samples).unwrap();
        mel.eval().unwrap();
        assert_eq!(mel.shape(), &[1, 80, 3000]);
        let min_v = mel.min(false).unwrap();
        let max_v = mel.max(false).unwrap();
        min_v.eval().unwrap();
        max_v.eval().unwrap();
        assert!(min_v.item_exact::<f32>().is_finite());
        assert!(max_v.item_exact::<f32>().is_finite());
        assert!(max_v.item_exact::<f32>() <= 2.0);

        let zp = log_mel_spectrogram_zero_padded_mel(&samples).unwrap();
        zp.eval().unwrap();
        assert_eq!(zp.shape(), &[1, 80, 3000]);
        let s = zp.as_slice::<f32>();
        // Frame 200 (2.0 s) is strictly in the zero-padded tail for 1.0 s audio.
        assert!(s[200].abs() < 1e-6, "expected 0.0 tail, got {}", s[200]);
    }
}
