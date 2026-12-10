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

    // 2. Center=True reflect pad by N_FFT/2 = 200 on both sides
    let pad = N_FFT / 2;
    let mut reflected = Vec::with_capacity(N_SAMPLES + 2 * pad);
    for i in (1..=pad).rev() {
        reflected.push(padded[i]);
    }
    reflected.extend_from_slice(&padded);
    for i in 0..pad {
        reflected.push(padded[N_SAMPLES - 2 - i]);
    }

    // 3. Periodic Hann window & framing -> (N_FRAMES, N_FFT) dropping the final (3001st) frame
    let hann: Vec<f32> = (0..N_FFT)
        .map(|k| 0.5 - 0.5 * (2.0 * PI * (k as f32) / (N_FFT as f32)).cos())
        .collect();
    let mut frames_flat = vec![0.0_f32; N_FRAMES * N_FFT];
    for f in 0..N_FRAMES {
        let src_base = f * HOP_LENGTH;
        let dst_base = f * N_FFT;
        for k in 0..N_FFT {
            frames_flat[dst_base + k] = reflected[src_base + k] * hann[k];
        }
    }

    let frames = Array::from_slice(&frames_flat, &[N_FRAMES as i32, N_FFT as i32]);
    let spec = rfft(&frames, N_FFT as i32, -1)?;
    let mag = ops::abs(&spec)?;
    let power = mag.square()?; // (3000, 201)

    let mel_fb = mel_filters_array(); // (201, 80)
    let mel = power.matmul(&mel_fb)?; // (3000, 80)
    let clamped = ops::maximum(&mel, Array::from_f32(1e-10))?;
    let log10 = ops::log10(&clamped)?;
    let max_val = log10.max(false)?;
    let floor = max_val.subtract(Array::from_f32(8.0))?;
    let log_clamped = ops::maximum(&log10, &floor)?;
    let norm = log_clamped
        .add(Array::from_f32(4.0))?
        .divide(Array::from_f32(4.0))?;

    // Transpose (3000, 80) -> (1, 80, 3000)
    let mel_bcl = norm
        .transpose_axes(&[1, 0])?
        .reshape(&[1, N_MELS as i32, N_FRAMES as i32])?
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
    }
}
