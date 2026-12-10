//! Shared Whisper-tiny audio encoder and frame-aligned feature extraction (`clade:RFC-87`).
//!
//! Both MuseTalk 1.5 and LatentSync 1.6 consume 16 kHz audio encoded through the exact same
//! 4-layer `whisper-tiny` encoder (`8.21M` params, `15.7 MiB` FP16, `~2.3 ms` per 30 s audio
//! on Apple M5 Pro), stacking all 5 hidden states into `(1, seq, 5, 384)` before slicing
//! per-video-frame `(50, 384)` conditioning windows.

#![forbid(unsafe_code)]

pub mod chunks;
pub mod error;
pub mod mel;
pub mod wav;
pub mod whisper;

pub use chunks::{
    apply_musetalk_pe, damp_and_smooth_audio_chunks, slice_latentsync_chunks, slice_musetalk_chunks,
};
pub use error::{AudioError, Result};
pub use mel::{N_FRAMES, N_MELS, N_SAMPLES, WHISPER_SAMPLE_RATE, log_mel_spectrogram};
pub use wav::{AudioBuffer16k, load_wav_16k_mono};
pub use whisper::WhisperEncoder;
