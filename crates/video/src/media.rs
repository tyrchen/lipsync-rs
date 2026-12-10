//! Synchronous `ffmpeg` / `ffprobe` media I/O with Apple Silicon VideoToolbox hardware encoding
//! (H.264, HEVC, HEVC with Alpha, ProRes 4444 with Alpha).
//!
//! All subprocess and file operations in this module execute on dedicated blocking I/O or CLI
//! threads (never on async Tokio worker threads).

#![allow(clippy::disallowed_types, clippy::disallowed_methods)]

use std::{
    io::{Read, Write},
    path::Path,
    process::{Child, Command, Stdio},
    sync::mpsc::{self, SyncSender},
    thread::{self, JoinHandle},
};

use lipsync_rs_core::VideoCodec;
use serde::Deserialize;

use crate::error::{Result, VideoError};

/// Probed video stream metadata.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VideoMeta {
    /// Display width in pixels (after rotation metadata is respected).
    pub width: u32,
    /// Display height in pixels.
    pub height: u32,
    /// Nominal frame rate.
    pub fps: f32,
    /// Estimated total frame count.
    pub num_frames: u32,
}

#[derive(Debug, Deserialize)]
struct FfprobeOutput {
    streams: Vec<FfprobeStream>,
}

#[derive(Debug, Deserialize)]
struct FfprobeStream {
    width: u32,
    height: u32,
    #[serde(default)]
    r_frame_rate: String,
    #[serde(default)]
    nb_frames: Option<String>,
    #[serde(default)]
    duration: Option<String>,
    #[serde(default)]
    side_data_list: Vec<FfprobeSideData>,
}

#[derive(Debug, Deserialize)]
struct FfprobeSideData {
    #[serde(default)]
    rotation: Option<i32>,
}

/// Probes video dimensions, rotation, and frame rate using `ffprobe`.
///
/// # Errors
///
/// Returns [`VideoError::Ffmpeg`] if `ffprobe` fails or finds no video stream.
pub fn probe_video(path: &Path) -> Result<VideoMeta> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,nb_frames,duration:stream_side_data=rotation",
            "-of",
            "json",
        ])
        .arg(path)
        .output()
        .map_err(|source| VideoError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    if !out.status.success() {
        return Err(VideoError::Ffmpeg {
            tool: "ffprobe",
            message: String::from_utf8_lossy(&out.stderr).trim().to_owned(),
        });
    }
    let parsed: FfprobeOutput = serde_json::from_slice(&out.stdout)?;
    let stream = parsed
        .streams
        .into_iter()
        .next()
        .ok_or_else(|| VideoError::Ffmpeg {
            tool: "ffprobe",
            message: format!("no video stream found in `{}`", path.display()),
        })?;

    let rotated_90 = stream
        .side_data_list
        .iter()
        .filter_map(|sd| sd.rotation)
        .any(|deg| deg.abs() % 180 == 90);
    let (width, height) = if rotated_90 {
        (stream.height, stream.width)
    } else {
        (stream.width, stream.height)
    };
    let fps = parse_fraction(&stream.r_frame_rate).unwrap_or(25.0);
    let num_frames = stream
        .nb_frames
        .as_deref()
        .and_then(|s| s.parse::<u32>().ok())
        .or_else(|| {
            stream
                .duration
                .as_deref()
                .and_then(|s| s.parse::<f32>().ok())
                .map(|d| (d * fps).round().max(1.0) as u32)
        })
        .unwrap_or(0);

    Ok(VideoMeta {
        width,
        height,
        fps,
        num_frames,
    })
}

fn parse_fraction(s: &str) -> Option<f32> {
    if let Some((num, den)) = s.split_once('/') {
        let n: f32 = num.parse().ok()?;
        let d: f32 = den.parse().ok()?;
        if d > 0.0 {
            return Some(n / d);
        }
    }
    s.parse().ok()
}

/// Decodes a video file into tightly-packed `RGB24` frames resampled to `target_fps` (typically
/// `25` fps), automatically honoring rotation metadata.
///
/// # Errors
///
/// Returns [`VideoError::Ffmpeg`] if `ffmpeg` exits unsuccessfully or produces zero frames.
pub fn decode_video_rgb24(path: &Path, target_fps: u32) -> Result<(VideoMeta, Vec<Vec<u8>>)> {
    decode_video_rgb24_capped(path, target_fps, None)
}

/// Decodes up to `max_frames` tightly-packed `RGB24` frames resampled to `target_fps` using
/// `ffmpeg -frames:v` so short renders skip decoding unused tail frames of long `.avatar` clips.
///
/// # Errors
///
/// Returns [`VideoError::Ffmpeg`] if `ffmpeg` exits unsuccessfully or produces zero frames.
pub fn decode_video_rgb24_capped(
    path: &Path,
    target_fps: u32,
    max_frames: Option<usize>,
) -> Result<(VideoMeta, Vec<Vec<u8>>)> {
    let meta = probe_video(path)?;
    let frame_bytes = (meta.width as usize)
        .saturating_mul(meta.height as usize)
        .saturating_mul(3);
    if frame_bytes == 0 {
        return Err(VideoError::Ffmpeg {
            tool: "ffmpeg",
            message: format!("invalid video dimensions {}x{}", meta.width, meta.height),
        });
    }

    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-v", "error", "-i"])
        .arg(path)
        .args(["-vf", &format!("fps={target_fps}")]);
    if let Some(cap) = max_frames
        && cap > 0
    {
        cmd.args(["-frames:v", &cap.to_string()]);
    }
    let mut child = cmd
        .args(["-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|source| VideoError::Io {
            path: path.to_path_buf(),
            source,
        })?;

    let mut stdout = child.stdout.take().ok_or_else(|| VideoError::Ffmpeg {
        tool: "ffmpeg",
        message: "failed to capture ffmpeg stdout".to_owned(),
    })?;

    let mut frames = Vec::new();
    loop {
        let mut buf = vec![0_u8; frame_bytes];
        match read_exact_or_eof(&mut stdout, &mut buf) {
            Ok(true) => frames.push(buf),
            Ok(false) => break,
            Err(source) => {
                let _ = child.wait();
                return Err(VideoError::Io {
                    path: path.to_path_buf(),
                    source,
                });
            }
        }
    }

    let output = child.wait_with_output().map_err(|source| VideoError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    if !output.status.success() {
        return Err(VideoError::Ffmpeg {
            tool: "ffmpeg",
            message: String::from_utf8_lossy(&output.stderr).trim().to_owned(),
        });
    }
    if frames.is_empty() {
        return Err(VideoError::Ffmpeg {
            tool: "ffmpeg",
            message: format!("decoded zero frames from `{}`", path.display()),
        });
    }

    let out_meta = VideoMeta {
        width: meta.width,
        height: meta.height,
        fps: target_fps as f32,
        num_frames: frames.len() as u32,
    };
    Ok((out_meta, frames))
}

/// Transcodes the input video to an exact `target_fps` VideoToolbox H.264 `.mov` inside an
/// `.avatar` directory so subsequent renders decode cleanly with exact frame alignment.
///
/// # Errors
///
/// Returns [`VideoError::Ffmpeg`] if transcoding fails.
pub fn transcode_source_frames_mov(src: &Path, dst: &Path, target_fps: u32) -> Result<()> {
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-i"])
        .arg(src)
        .args([
            "-an",
            "-vf",
            &format!("fps={target_fps}"),
            "-c:v",
            "h264_videotoolbox",
            "-b:v",
            "12M",
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(dst)
        .output()
        .map_err(|source| VideoError::Io {
            path: dst.to_path_buf(),
            source,
        })?;
    if !out.status.success() {
        return Err(VideoError::Ffmpeg {
            tool: "ffmpeg",
            message: String::from_utf8_lossy(&out.stderr).trim().to_owned(),
        });
    }
    Ok(())
}

/// Encodes preprocessed `RGB24` frames directly to a `target_fps` VideoToolbox H.264 `.mov`
/// (used when preprocessing such as `--deglare-glasses` modifies source background frames).
///
/// # Errors
///
/// Returns [`VideoError::Ffmpeg`] or [`VideoError::Io`] if encoding fails.
pub fn encode_source_frames_rgb24_mov(
    frames: &[Vec<u8>],
    width: u32,
    height: u32,
    target_fps: u32,
    dst: &Path,
) -> Result<()> {
    let mut child = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            &format!("{width}x{height}"),
            "-r",
            &target_fps.to_string(),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "h264_videotoolbox",
            "-b:v",
            "12M",
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(dst)
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|source| VideoError::Io {
            path: dst.to_path_buf(),
            source,
        })?;

    if let Some(mut stdin) = child.stdin.take() {
        for frame in frames {
            stdin.write_all(frame).map_err(|source| VideoError::Io {
                path: dst.to_path_buf(),
                source,
            })?;
        }
    }

    let out = child.wait_with_output().map_err(|source| VideoError::Io {
        path: dst.to_path_buf(),
        source,
    })?;
    if !out.status.success() {
        return Err(VideoError::Ffmpeg {
            tool: "ffmpeg",
            message: String::from_utf8_lossy(&out.stderr).trim().to_owned(),
        });
    }
    Ok(())
}

/// Streaming VideoToolbox video writer accepting tightly-packed `RGBA8` frames from the GPU
/// compositor and muxing optional WAV audio in a single pass.
///
/// Uses a bounded background writer thread (`16`-frame queue) so `ffmpeg` pipe writes and
/// VideoToolbox hardware encoding overlap asynchronously with MLX GPU inference.
#[derive(Debug)]
pub struct VideoWriter {
    child: Child,
    tx: Option<SyncSender<Vec<u8>>>,
    writer_thread: Option<JoinHandle<std::io::Result<()>>>,
    expected_frame_bytes: usize,
    output_path: std::path::PathBuf,
}

impl VideoWriter {
    /// Spawns an `ffmpeg` VideoToolbox encoder process writing to `output_path`.
    ///
    /// # Errors
    ///
    /// Returns [`VideoError::Io`] or [`VideoError::Ffmpeg`] if the encoder process cannot start.
    pub fn start(
        output_path: &Path,
        width: u32,
        height: u32,
        fps: u32,
        codec: VideoCodec,
        audio_wav: Option<&Path>,
    ) -> Result<Self> {
        let mut cmd = Command::new("ffmpeg");
        cmd.args([
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-s",
            &format!("{width}x{height}"),
            "-r",
            &fps.to_string(),
            "-i",
            "pipe:0",
        ]);

        if let Some(wav) = audio_wav {
            cmd.arg("-i").arg(wav);
        }

        match codec {
            VideoCodec::H264 => {
                cmd.args([
                    "-c:v",
                    "h264_videotoolbox",
                    "-b:v",
                    "8M",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                ]);
            }
            VideoCodec::Hevc => {
                cmd.args([
                    "-c:v",
                    "hevc_videotoolbox",
                    "-b:v",
                    "8M",
                    "-vtag",
                    "hvc1",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                ]);
            }
            VideoCodec::HevcAlpha => {
                cmd.args([
                    "-c:v",
                    "hevc_videotoolbox",
                    "-alpha_quality",
                    "0.75",
                    "-b:v",
                    "8M",
                    "-vtag",
                    "hvc1",
                    "-pix_fmt",
                    "bgra",
                    "-movflags",
                    "+faststart",
                ]);
            }
            VideoCodec::ProRes4444 => {
                cmd.args([
                    "-c:v",
                    "prores_ks",
                    "-profile:v",
                    "4444",
                    "-pix_fmt",
                    "yuva444p10le",
                ]);
            }
            _ => {
                cmd.args([
                    "-c:v",
                    "h264_videotoolbox",
                    "-b:v",
                    "8M",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                ]);
            }
        }

        if audio_wav.is_some() {
            cmd.args(["-map", "0:v:0", "-map", "1:a:0", "-shortest"]);
            if matches!(codec, VideoCodec::ProRes4444) {
                cmd.args(["-c:a", "pcm_s16le"]);
            } else {
                cmd.args(["-c:a", "aac", "-b:a", "192k"]);
            }
        }

        cmd.arg(output_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        let mut child = cmd.spawn().map_err(|source| VideoError::Io {
            path: output_path.to_path_buf(),
            source,
        })?;
        let mut stdin = child.stdin.take().ok_or_else(|| VideoError::Ffmpeg {
            tool: "ffmpeg",
            message: "failed to capture ffmpeg stdin pipe".to_owned(),
        })?;
        let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(16);
        let writer_thread = thread::spawn(move || -> std::io::Result<()> {
            for frame in rx {
                stdin.write_all(&frame)?;
            }
            stdin.flush()?;
            Ok(())
        });
        Ok(Self {
            child,
            tx: Some(tx),
            writer_thread: Some(writer_thread),
            expected_frame_bytes: (width as usize) * (height as usize) * 4,
            output_path: output_path.to_path_buf(),
        })
    }

    /// Writes one tightly-packed `RGBA8` frame (`width * height * 4` bytes) by cloning into the
    /// async encoder queue.
    ///
    /// # Errors
    ///
    /// Returns [`VideoError::Ffmpeg`] on size mismatch or broken pipe.
    pub fn write_rgba_frame(&mut self, rgba: &[u8]) -> Result<()> {
        self.write_rgba_frame_owned(rgba.to_vec())
    }

    /// Enqueues an owned `RGBA8` frame (`width * height * 4` bytes) onto the async VideoToolbox
    /// writer thread with zero extra copy.
    ///
    /// # Errors
    ///
    /// Returns [`VideoError::Ffmpeg`] on size mismatch or broken pipe.
    pub fn write_rgba_frame_owned(&mut self, rgba: Vec<u8>) -> Result<()> {
        if rgba.len() != self.expected_frame_bytes {
            return Err(VideoError::Ffmpeg {
                tool: "ffmpeg",
                message: format!(
                    "RGBA frame size mismatch: expected {}, got {}",
                    self.expected_frame_bytes,
                    rgba.len()
                ),
            });
        }
        let tx = self.tx.as_ref().ok_or_else(|| VideoError::Ffmpeg {
            tool: "ffmpeg",
            message: "VideoWriter encoder queue already closed".to_owned(),
        })?;
        tx.send(rgba).map_err(|_| VideoError::Ffmpeg {
            tool: "ffmpeg",
            message: "VideoWriter background pipe closed unexpectedly".to_owned(),
        })
    }

    /// Finalizes the stream, drains the async writer queue, and verifies `ffmpeg` exited cleanly.
    ///
    /// # Errors
    ///
    /// Returns [`VideoError::Ffmpeg`] if encoding or muxing failed.
    pub fn finish(mut self) -> Result<()> {
        drop(self.tx.take());
        if let Some(handle) = self.writer_thread.take() {
            let io_res = handle.join().map_err(|_| VideoError::Ffmpeg {
                tool: "ffmpeg",
                message: "VideoWriter background thread panicked".to_owned(),
            })?;
            io_res.map_err(|source| VideoError::Io {
                path: self.output_path.clone(),
                source,
            })?;
        }
        let out = self
            .child
            .wait_with_output()
            .map_err(|source| VideoError::Io {
                path: self.output_path.clone(),
                source,
            })?;
        if !out.status.success() {
            return Err(VideoError::Ffmpeg {
                tool: "ffmpeg",
                message: String::from_utf8_lossy(&out.stderr).trim().to_owned(),
            });
        }
        Ok(())
    }
}

fn read_exact_or_eof(r: &mut impl Read, buf: &mut [u8]) -> std::io::Result<bool> {
    let mut filled = 0;
    while filled < buf.len() {
        let n = r.read(&mut buf[filled..])?;
        if n == 0 {
            return Ok(false);
        }
        filled += n;
    }
    Ok(true)
}
