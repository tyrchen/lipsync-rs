//! Pure-Rust WAV loader and 16 kHz mono resampler.
//!
//! Runs synchronously during audio preprocessing (outside async Tokio workers).
#![allow(clippy::disallowed_types, clippy::disallowed_methods)]

use std::path::Path;

use hound::{SampleFormat, WavReader};

use crate::{
    error::{AudioError, Result},
    mel::WHISPER_SAMPLE_RATE,
};

/// Decoded mono PCM samples resampled to 16 kHz (`f32` in `[-1.0, 1.0]`).
#[derive(Debug, Clone)]
pub struct AudioBuffer16k {
    /// Mono 16 kHz samples.
    pub samples: Vec<f32>,
    /// Original source sample rate in Hz (e.g., `48000` for VoxCPM2).
    pub source_sample_rate: u32,
}

impl AudioBuffer16k {
    /// Audio duration in seconds.
    #[must_use]
    pub fn duration_secs(&self) -> f64 {
        self.samples.len() as f64 / f64::from(WHISPER_SAMPLE_RATE)
    }
}

/// Loads any PCM/float WAV file (mono or multi-channel, any sample rate) and converts it
/// into a 16 kHz mono [`AudioBuffer16k`] suitable for Whisper.
///
/// # Errors
///
/// Returns [`AudioError::Wav`] if the file cannot be opened or decoded, or
/// [`AudioError::InvalidAudio`] if it contains zero samples.
pub fn load_wav_16k_mono(path: impl AsRef<Path>) -> Result<AudioBuffer16k> {
    let path = path.as_ref();
    let mut reader = WavReader::open(path).map_err(|e| AudioError::Wav {
        path: path.to_path_buf(),
        message: e.to_string(),
    })?;
    let spec = reader.spec();
    let channels = usize::from(spec.channels.max(1));
    let src_sr = spec.sample_rate;
    if src_sr == 0 {
        return Err(AudioError::InvalidAudio(
            "WAV header reported sample_rate = 0".to_owned(),
        ));
    }

    let interleaved: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (SampleFormat::Float, _) => reader
            .samples::<f32>()
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| AudioError::Wav {
                path: path.to_path_buf(),
                message: e.to_string(),
            })?,
        (SampleFormat::Int, bits) => {
            let max_val = (1_i64 << (bits.saturating_sub(1).min(31))) as f32;
            reader
                .samples::<i32>()
                .map(|r| r.map(|v| (v as f32) / max_val))
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|e| AudioError::Wav {
                    path: path.to_path_buf(),
                    message: e.to_string(),
                })?
        }
    };

    if interleaved.is_empty() {
        return Err(AudioError::InvalidAudio(
            "WAV file contains zero audio samples".to_owned(),
        ));
    }

    // Downmix to mono
    let mono: Vec<f32> = if channels == 1 {
        interleaved
    } else {
        interleaved
            .chunks_exact(channels)
            .map(|frame| frame.iter().sum::<f32>() / (channels as f32))
            .collect()
    };

    let samples = if src_sr == WHISPER_SAMPLE_RATE {
        mono
    } else {
        resample_windowed_sinc(&mono, src_sr, WHISPER_SAMPLE_RATE)
    };

    Ok(AudioBuffer16k {
        samples,
        source_sample_rate: src_sr,
    })
}

/// High-quality windowed-sinc resampler (Kaiser-like Hann-windowed 16-tap sinc with
/// low-pass anti-aliasing cutoff when downsampling, e.g., 48 kHz -> 16 kHz).
fn resample_windowed_sinc(input: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    let ratio = f64::from(dst_sr) / f64::from(src_sr);
    let out_len = ((input.len() as f64) * ratio).round().max(1.0) as usize;
    let cutoff = ratio.min(1.0) * 0.92;
    let half_taps: isize = 12;
    let radius = (half_taps as f64) / cutoff;
    let max_idx = input.len().saturating_sub(1) as isize;
    let mut out = Vec::with_capacity(out_len);

    for i in 0..out_len {
        let src_pos = (i as f64) / ratio;
        let center = src_pos.floor() as isize;
        let start = (center - radius.ceil() as isize).max(0);
        let end = (center + radius.ceil() as isize).min(max_idx);

        let mut acc = 0.0_f64;
        let mut norm = 0.0_f64;
        for j in start..=end {
            let x = src_pos - (j as f64);
            let u = x / radius;
            if u.abs() >= 1.0 {
                continue;
            }
            let window = 0.5 * (1.0 + (std::f64::consts::PI * u).cos());
            let sinc = if x.abs() < 1e-8 {
                1.0
            } else {
                let px = std::f64::consts::PI * cutoff * x;
                px.sin() / px
            };
            let w = window * sinc;
            acc += f64::from(input[j as usize]) * w;
            norm += w;
        }
        out.push(if norm.abs() > 1e-9 {
            (acc / norm) as f32
        } else {
            0.0
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use hound::{WavSpec, WavWriter};
    use tempfile::tempdir;

    use super::*;

    #[test]
    fn test_should_load_and_downsample_48k_wav_to_16k() {
        let dir = tempdir().unwrap();
        let wav_path = dir.path().join("tone.wav");
        let spec = WavSpec {
            channels: 1,
            sample_rate: 48_000,
            bits_per_sample: 16,
            sample_format: SampleFormat::Int,
        };
        let mut writer = WavWriter::create(&wav_path, spec).unwrap();
        for i in 0..48_000 {
            let t = (i as f32) / 48_000.0;
            let s = (2.0 * std::f32::consts::PI * 440.0 * t).sin() * 0.5;
            writer.write_sample((s * 32767.0) as i16).unwrap();
        }
        writer.finalize().unwrap();

        let buf = load_wav_16k_mono(&wav_path).unwrap();
        assert_eq!(buf.source_sample_rate, 48_000);
        assert_eq!(buf.samples.len(), 16_000);
        assert!((buf.duration_secs() - 1.0).abs() < 1e-3);
    }
}
