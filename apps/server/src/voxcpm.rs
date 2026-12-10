//! Local `voxcpm-rs` HTTP daemon discovery and text-to-speech synthesis bridge.
//!
//! Auto-discovers a running `voxcpm` daemon from `~/.voxcpm/daemon.json` (falling back to
//! `http://127.0.0.1:8080`), queries saved cloned voices & presets, and calls `POST /v1/tts`
//! to produce 48 kHz PCM16 WAV narration ready for `lipsync-rs`.

use std::{path::PathBuf, time::Duration};

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Default local `voxcpm-rs` bind URL when no `~/.voxcpm/daemon.json` is present.
pub const DEFAULT_VOXCPM_URL: &str = "http://127.0.0.1:8080";

/// Discovers the best default `voxcpm-rs` base URL from `--voxcpm-url`, `~/.voxcpm/daemon.json`,
/// or [`DEFAULT_VOXCPM_URL`].
pub async fn discover_voxcpm_url(explicit: Option<&str>) -> String {
    if let Some(url) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        return normalize_base_url(url);
    }
    if let Some(home) = std::env::var_os("HOME") {
        let daemon_json = PathBuf::from(home).join(".voxcpm").join("daemon.json");
        if let Ok(raw) = tokio::fs::read_to_string(daemon_json).await
            && let Ok(val) = serde_json::from_str::<Value>(&raw)
        {
            if let Some(url) = val.get("url").and_then(Value::as_str) {
                return normalize_base_url(url);
            }
            if let Some(bind) = val
                .get("bind")
                .or_else(|| val.get("bind_addr"))
                .or_else(|| val.get("bindAddr"))
                .and_then(Value::as_str)
            {
                let host = bind.replace("0.0.0.0", "127.0.0.1");
                if host.starts_with("http://") || host.starts_with("https://") {
                    return normalize_base_url(&host);
                }
                return format!("http://{host}");
            }
        }
    }
    DEFAULT_VOXCPM_URL.to_owned()
}

/// Normalizes a user-supplied base URL (strips trailing slashes, adds `http://` if omitted).
#[must_use]
pub fn normalize_base_url(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        trimmed.to_owned()
    } else {
        format!("http://{trimmed}")
    }
}

/// Summary of one saved voice returned by `voxcpm-rs` `GET /v1/voices`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VoxCpmVoice {
    /// Unique voice identifier (passed as `voice` in `POST /v1/tts`).
    pub name: String,
    /// Optional human description.
    #[serde(default)]
    pub description: Option<String>,
    /// Whether this voice has a cached ultimate-clone prompt audio clip.
    #[serde(default)]
    pub has_prompt_audio: bool,
}

/// Summary of one built-in voice preset returned by `voxcpm-rs` `GET /v1/presets`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VoxCpmPreset {
    /// Preset identifier.
    pub id: String,
    /// Human-readable label.
    #[serde(default)]
    pub label: Option<String>,
    /// Optional style instruction preview.
    #[serde(default)]
    pub instruct: Option<String>,
}

/// Live connection status and catalog returned by `GET /v1/studio/voxcpm/status`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct VoxCpmStatus {
    /// Whether the local `voxcpm` daemon responded cleanly to `/health`.
    pub connected: bool,
    /// Effective base URL queried.
    pub url: String,
    /// Loaded model identifier reported by `voxcpm` (if available).
    pub model: Option<String>,
    /// Saved cloned voices available on the daemon.
    pub voices: Vec<VoxCpmVoice>,
    /// Built-in presets available on the daemon.
    pub presets: Vec<VoxCpmPreset>,
    /// Error summary when disconnected.
    pub error: Option<String>,
}

/// Parameters forwarded to `voxcpm-rs` `POST /v1/tts`.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VoxCpmTtsInput {
    /// Optional override for the `voxcpm` base URL.
    #[serde(default)]
    pub url: Option<String>,
    /// Narration script text to synthesize.
    pub text: String,
    /// Saved cloned voice name (preferred).
    #[serde(default)]
    pub voice: Option<String>,
    /// Optional built-in voice preset ID (used when `voice` is empty).
    #[serde(default)]
    pub preset: Option<String>,
    /// Optional style instruction (voice design mode).
    #[serde(default)]
    pub instruct: Option<String>,
    /// Playback speaking rate (`0.5..=2.0`, default `1.0`).
    #[serde(default)]
    pub speed: Option<f32>,
    /// Guidance scale (`1.0..=5.0`, default `2.0`).
    #[serde(default)]
    pub cfg: Option<f32>,
    /// Diffusion steps (default `10`).
    #[serde(default)]
    pub steps: Option<usize>,
    /// Optional deterministic RNG seed.
    #[serde(default)]
    pub seed: Option<u64>,
}

/// Synthesized WAV payload and synthesis telemetry returned by `voxcpm-rs`.
#[derive(Debug)]
pub struct VoxCpmSynthesisOutput {
    /// Raw 48 kHz PCM16 WAV bytes.
    pub wav_bytes: Vec<u8>,
    /// Reported audio duration in seconds (if header present).
    pub duration_secs: Option<f64>,
    /// Reported real-time factor (if header present).
    pub rtf: Option<f64>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct UpstreamTtsPayload {
    text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    voice: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    preset: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    instruct: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    speed: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cfg: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    steps: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    seed: Option<u64>,
}

/// Probes `voxcpm-rs` health, voices, and presets with a short timeout.
pub async fn fetch_status(client: &reqwest::Client, base_url: &str) -> VoxCpmStatus {
    let url = normalize_base_url(base_url);
    let health_resp = client
        .get(format!("{url}/health"))
        .timeout(Duration::from_secs(3))
        .send()
        .await;

    let health_val = match health_resp {
        Ok(resp) if resp.status().is_success() => resp.json::<Value>().await.ok(),
        Ok(resp) => {
            return VoxCpmStatus {
                connected: false,
                url,
                model: None,
                voices: Vec::new(),
                presets: Vec::new(),
                error: Some(format!("voxcpm /health returned HTTP {}", resp.status())),
            };
        }
        Err(err) => {
            return VoxCpmStatus {
                connected: false,
                url,
                model: None,
                voices: Vec::new(),
                presets: Vec::new(),
                error: Some(format!("cannot reach voxcpm: {err}")),
            };
        }
    };

    let model = health_val.as_ref().and_then(|v| {
        v.get("model")
            .or_else(|| v.get("modelId"))
            .or_else(|| v.get("model_id"))
            .and_then(Value::as_str)
            .map(ToOwned::to_owned)
    });

    let voices = match client
        .get(format!("{url}/v1/voices"))
        .timeout(Duration::from_secs(3))
        .send()
        .await
    {
        Ok(resp) if resp.status().is_success() => resp
            .json::<Vec<Value>>()
            .await
            .unwrap_or_default()
            .into_iter()
            .filter_map(|v| {
                let name = v.get("name").and_then(Value::as_str)?.to_owned();
                let description = v
                    .get("description")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
                let has_prompt_audio = v
                    .get("hasPromptAudio")
                    .or_else(|| v.get("has_prompt_audio"))
                    .or_else(|| v.get("promptAudio"))
                    .is_some_and(|x| x.as_bool().unwrap_or(x.is_string()));
                Some(VoxCpmVoice {
                    name,
                    description,
                    has_prompt_audio,
                })
            })
            .collect(),
        _ => Vec::new(),
    };

    let presets = match client
        .get(format!("{url}/v1/presets"))
        .timeout(Duration::from_secs(3))
        .send()
        .await
    {
        Ok(resp) if resp.status().is_success() => resp
            .json::<Vec<Value>>()
            .await
            .unwrap_or_default()
            .into_iter()
            .filter_map(|v| {
                let id = v
                    .get("id")
                    .or_else(|| v.get("name"))
                    .and_then(Value::as_str)?
                    .to_owned();
                let label = v
                    .get("label")
                    .or_else(|| v.get("title"))
                    .or_else(|| v.get("name"))
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
                let instruct = v
                    .get("instruct")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
                Some(VoxCpmPreset {
                    id,
                    label,
                    instruct,
                })
            })
            .collect(),
        _ => Vec::new(),
    };

    VoxCpmStatus {
        connected: true,
        url,
        model,
        voices,
        presets,
        error: None,
    }
}

/// Calls `voxcpm-rs` `POST /v1/tts` and returns the synthesized 48 kHz WAV bytes.
///
/// # Errors
///
/// Returns a descriptive error string if the input text is empty, the daemon is unreachable,
/// or `voxcpm-rs` returns a non-success status.
pub async fn synthesize_wav(
    client: &reqwest::Client,
    default_url: &str,
    input: &VoxCpmTtsInput,
) -> Result<VoxCpmSynthesisOutput, String> {
    let text = input.text.trim();
    if text.is_empty() {
        return Err("narration text must not be empty".to_owned());
    }

    let base_url = input
        .url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map_or_else(|| normalize_base_url(default_url), normalize_base_url);

    let voice = input
        .voice
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let preset = if voice.is_some() {
        None
    } else {
        input
            .preset
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
    };
    let instruct = input
        .instruct
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);

    let payload = UpstreamTtsPayload {
        text: text.to_owned(),
        voice,
        preset,
        instruct,
        speed: input.speed,
        cfg: input.cfg,
        steps: input.steps,
        seed: input.seed,
    };

    let resp = client
        .post(format!("{base_url}/v1/tts"))
        .timeout(Duration::from_secs(300))
        .json(&payload)
        .send()
        .await
        .map_err(|e| format!("failed to call voxcpm at {base_url}/v1/tts: {e}"))?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(format!("voxcpm TTS failed (HTTP {status}): {body}"));
    }

    let duration_secs = resp
        .headers()
        .get("x-voxcpm-duration-secs")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<f64>().ok());
    let rtf = resp
        .headers()
        .get("x-voxcpm-rtf")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<f64>().ok());

    let wav_bytes = resp
        .bytes()
        .await
        .map_err(|e| format!("failed to read voxcpm WAV body: {e}"))?
        .to_vec();
    if wav_bytes.len() < 44 {
        return Err("voxcpm returned an empty or truncated WAV payload".to_owned());
    }

    Ok(VoxCpmSynthesisOutput {
        wav_bytes,
        duration_secs,
        rtf,
    })
}
