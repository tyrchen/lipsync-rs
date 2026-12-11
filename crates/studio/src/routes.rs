//! Axum HTTP router for `lipsync-rs-server` + embedded Lipsync Studio WebUI.

use std::sync::Arc;

use axum::{
    Json, Router,
    body::Bytes,
    extract::{DefaultBodyLimit, Path, Query, State},
    http::{HeaderMap, HeaderValue, StatusCode, header},
    response::{Html, IntoResponse, Response},
    routing::{delete, get, post},
};
use lipsync_rs_loader::ModelAsset;
use serde::{Deserialize, Serialize};

use crate::{
    actor::{PrepareRequest, RenderRequest},
    studio::{
        ImportAvatarRequest, StudioRenderRequest, StudioState, copy_dir_recursive,
        generate_avatar_thumbnail, sanitize_ext, sanitize_id, slugify_name,
        transcode_audio_to_wav_48k, wav_duration_secs,
    },
    voxcpm::{self, VoxCpmTtsInput},
};

const STUDIO_HTML: &str = include_str!("../assets/index.html");
const DOCS_HTML: &str = include_str!("../assets/docs.html");

/// 512 MiB upload limit for local webcam / `.mov` / `.mp4` avatar recordings.
const MAX_UPLOAD_BYTES: usize = 512 * 1024 * 1024;

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct ErrorBody {
    error: String,
}

struct ApiError(StatusCode, String);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.0, Json(ErrorBody { error: self.1 })).into_response()
    }
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct UploadAvatarQuery {
    name: String,
    #[serde(default)]
    ext: Option<String>,
    #[serde(default = "default_true")]
    deglare: bool,
    #[serde(default = "default_true")]
    encode256: bool,
    #[serde(default = "default_true")]
    encode512: bool,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct UploadAudioQuery {
    #[serde(default)]
    ext: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct VoxCpmStatusQuery {
    #[serde(default)]
    url: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct DownloadModelRequest {
    model: String,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct StudioInfoResponse {
    version: &'static str,
    chip: String,
    mlx_nax_available: bool,
    loaded_engines: Vec<lipsync_rs_core::EngineKind>,
    active_memory_bytes: usize,
    peak_memory_bytes: usize,
    uptime_secs: u64,
    data_dir: String,
    voxcpm_url: String,
    capabilities: crate::studio::ModelCapabilities,
    model_catalog: Vec<crate::studio::ModelCatalogItem>,
    downloading_models: Vec<crate::studio::ModelDownloadStatus>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct AudioReadyResponse {
    audio_id: String,
    audio_url: String,
    duration_secs: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    rtf: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    voice: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<String>,
}

/// Builds the full HTTP v1 + Studio WebUI router backed by the dedicated MLX GPU actor.
pub fn build_router(state: Arc<StudioState>) -> Router {
    Router::new()
        // Embedded Studio WebUI & interactive API docs
        .route("/", get(handle_studio_index))
        .route("/docs", get(handle_docs_index))
        // Core daemon API
        .route("/v1/health", get(handle_health))
        .route("/v1/prepare", post(handle_prepare))
        .route("/v1/render", post(handle_render))
        .route("/v1/unload", post(handle_unload))
        // Studio info & VoxCPM bridge
        .route("/v1/studio/info", get(handle_studio_info))
        .route("/v1/studio/models/download", post(handle_download_model))
        .route("/v1/studio/voxcpm/status", get(handle_voxcpm_status))
        .route("/v1/studio/voxcpm/tts", post(handle_voxcpm_tts))
        // Studio Avatar library
        .route("/v1/studio/avatars", get(handle_list_avatars))
        .route(
            "/v1/studio/avatars/upload",
            post(handle_upload_avatar).layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES)),
        )
        .route("/v1/studio/avatars/import", post(handle_import_avatar))
        .route("/v1/studio/avatars/{id}/thumb", get(handle_avatar_thumb))
        .route("/v1/studio/avatars/{id}", delete(handle_delete_avatar))
        // Studio Audio staging (upload / browser mic / voxcpm preview)
        .route(
            "/v1/studio/audio/upload",
            post(handle_upload_audio).layer(DefaultBodyLimit::max(64 * 1024 * 1024)),
        )
        .route("/v1/studio/audio/{id}", get(handle_get_audio))
        // Studio Async Render & Jobs & Clip history
        .route("/v1/studio/render", post(handle_studio_render))
        .route("/v1/studio/jobs", get(handle_list_jobs))
        .route("/v1/studio/jobs/{id}", get(handle_get_job))
        .route("/v1/studio/outputs", get(handle_list_outputs))
        .route(
            "/v1/studio/outputs/{filename}",
            get(handle_get_output).delete(handle_delete_output),
        )
        .with_state(state)
}

async fn handle_studio_index() -> Html<&'static str> {
    Html(STUDIO_HTML)
}

async fn handle_docs_index() -> Html<&'static str> {
    Html(DOCS_HTML)
}

async fn handle_health(
    State(state): State<Arc<StudioState>>,
) -> Result<impl IntoResponse, ApiError> {
    let resp = state
        .actor
        .health()
        .await
        .map_err(|e| ApiError(StatusCode::SERVICE_UNAVAILABLE, e))?;
    Ok(Json(resp))
}

async fn handle_prepare(
    State(state): State<Arc<StudioState>>,
    Json(req): Json<PrepareRequest>,
) -> Result<impl IntoResponse, ApiError> {
    let manifest = state
        .actor
        .prepare(req)
        .await
        .map_err(|e| ApiError(StatusCode::BAD_REQUEST, e))?;
    Ok(Json(manifest))
}

async fn handle_render(
    State(state): State<Arc<StudioState>>,
    Json(req): Json<RenderRequest>,
) -> Result<impl IntoResponse, ApiError> {
    let stats = state
        .actor
        .render(req)
        .await
        .map_err(|e| ApiError(StatusCode::BAD_REQUEST, e))?;
    Ok(Json(stats))
}

async fn handle_unload(
    State(state): State<Arc<StudioState>>,
) -> Result<impl IntoResponse, ApiError> {
    let resp = state
        .actor
        .unload()
        .await
        .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    Ok(Json(resp))
}

async fn handle_studio_info(
    State(state): State<Arc<StudioState>>,
) -> Result<impl IntoResponse, ApiError> {
    let h = state
        .actor
        .health()
        .await
        .map_err(|e| ApiError(StatusCode::SERVICE_UNAVAILABLE, e))?;
    Ok(Json(StudioInfoResponse {
        version: lipsync_rs_core::VERSION,
        chip: h.chip,
        mlx_nax_available: h.mlx_nax_available,
        loaded_engines: h.loaded_engines,
        active_memory_bytes: h.active_memory_bytes,
        peak_memory_bytes: h.peak_memory_bytes,
        uptime_secs: h.uptime_secs,
        data_dir: state.data_dir.display().to_string(),
        voxcpm_url: state.default_voxcpm_url.clone(),
        capabilities: state.capabilities(),
        model_catalog: state.model_catalog(),
        downloading_models: state.active_download_statuses(),
    }))
}

async fn handle_download_model(
    State(state): State<Arc<StudioState>>,
    Json(req): Json<DownloadModelRequest>,
) -> Result<impl IntoResponse, ApiError> {
    if req.model.len() > 64 {
        return Err(ApiError(
            StatusCode::BAD_REQUEST,
            "model identifier exceeds maximum length".to_owned(),
        ));
    }
    let asset = req
        .model
        .parse::<ModelAsset>()
        .map_err(|msg| ApiError(StatusCode::BAD_REQUEST, msg))?;
    let resp = state.start_model_download(asset).await;
    let code = if resp.already_installed {
        StatusCode::OK
    } else {
        StatusCode::ACCEPTED
    };
    Ok((code, Json(resp)))
}

async fn handle_voxcpm_status(
    State(state): State<Arc<StudioState>>,
    Query(q): Query<VoxCpmStatusQuery>,
) -> impl IntoResponse {
    let url = q
        .url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&state.default_voxcpm_url);
    Json(voxcpm::fetch_status(&state.http, url).await)
}

async fn handle_voxcpm_tts(
    State(state): State<Arc<StudioState>>,
    Json(input): Json<VoxCpmTtsInput>,
) -> Result<impl IntoResponse, ApiError> {
    let synth = voxcpm::synthesize_wav(&state.http, &state.default_voxcpm_url, &input)
        .await
        .map_err(|e| ApiError(StatusCode::BAD_GATEWAY, e))?;
    let audio_id = state.next_id("tts");
    let wav_path = state.audio_dir().join(format!("{audio_id}.wav"));
    tokio::fs::write(&wav_path, &synth.wav_bytes)
        .await
        .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let duration_secs = match synth.duration_secs {
        Some(d) => d,
        None => wav_duration_secs(&wav_path).await,
    };

    Ok(Json(AudioReadyResponse {
        audio_url: format!("/v1/studio/audio/{audio_id}"),
        audio_id,
        duration_secs,
        rtf: synth.rtf,
        voice: input.voice,
        text: Some(input.text),
    }))
}

async fn handle_list_avatars(State(state): State<Arc<StudioState>>) -> impl IntoResponse {
    Json(state.list_avatars().await)
}

async fn handle_upload_avatar(
    State(state): State<Arc<StudioState>>,
    Query(q): Query<UploadAvatarQuery>,
    body: Bytes,
) -> Result<impl IntoResponse, ApiError> {
    let display_name = q.name.trim().to_owned();
    if display_name.is_empty() {
        return Err(ApiError(
            StatusCode::BAD_REQUEST,
            "avatar `name` must not be empty".to_owned(),
        ));
    }
    if body.len() < 1024 {
        return Err(ApiError(
            StatusCode::BAD_REQUEST,
            "uploaded video is empty or too small".to_owned(),
        ));
    }
    let ext = q.ext.unwrap_or_else(|| "webm".to_owned());
    let (job, avatar_id) = state.spawn_prepare_upload(
        body.to_vec(),
        display_name,
        ext,
        q.deglare,
        q.encode256,
        q.encode512,
    );
    Ok((
        StatusCode::ACCEPTED,
        Json(serde_json::json!({
            "job": job,
            "avatarId": avatar_id,
        })),
    ))
}

async fn handle_import_avatar(
    State(state): State<Arc<StudioState>>,
    Json(req): Json<ImportAvatarRequest>,
) -> Result<impl IntoResponse, ApiError> {
    if !req.source_dir.join("manifest.json").exists() {
        return Err(ApiError(
            StatusCode::BAD_REQUEST,
            format!(
                "`{}` is not a valid .avatar directory (missing manifest.json)",
                req.source_dir.display()
            ),
        ));
    }
    let fallback_name = req
        .source_dir
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "avatar".to_owned());
    let base_slug = slugify_name(req.name.as_deref().unwrap_or(&fallback_name));
    let target_id = if state.avatars_dir().join(&base_slug).exists() {
        state.next_id(&base_slug)
    } else {
        base_slug
    };
    let dst = state.avatars_dir().join(&target_id);
    copy_dir_recursive(&req.source_dir, &dst)
        .await
        .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e))?;

    let src_mov = dst.join("source_frames.mov");
    let thumb_jpg = dst.join("thumb.jpg");
    if src_mov.exists() && !thumb_jpg.exists() {
        let _ = generate_avatar_thumbnail(&src_mov, &thumb_jpg).await;
    }

    Ok(Json(serde_json::json!({ "avatarId": target_id })))
}

async fn handle_avatar_thumb(
    State(state): State<Arc<StudioState>>,
    Path(id): Path<String>,
) -> Result<Response, ApiError> {
    let safe = sanitize_id(&id)
        .ok_or_else(|| ApiError(StatusCode::BAD_REQUEST, "invalid avatar id".to_owned()))?;
    let thumb_path = state.avatars_dir().join(&safe).join("thumb.jpg");
    let bytes = tokio::fs::read(&thumb_path)
        .await
        .map_err(|_| ApiError(StatusCode::NOT_FOUND, "thumbnail not found".to_owned()))?;
    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("image/jpeg"));
    headers.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("public, max-age=3600"),
    );
    Ok((StatusCode::OK, headers, bytes).into_response())
}

async fn handle_delete_avatar(
    State(state): State<Arc<StudioState>>,
    Path(id): Path<String>,
) -> Result<impl IntoResponse, ApiError> {
    let safe = sanitize_id(&id)
        .ok_or_else(|| ApiError(StatusCode::BAD_REQUEST, "invalid avatar id".to_owned()))?;
    let dir = state.avatars_dir().join(&safe);
    if !dir.exists() {
        return Err(ApiError(
            StatusCode::NOT_FOUND,
            format!("avatar `{safe}` not found"),
        ));
    }
    tokio::fs::remove_dir_all(&dir)
        .await
        .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(serde_json::json!({ "deleted": safe })))
}

async fn handle_upload_audio(
    State(state): State<Arc<StudioState>>,
    Query(q): Query<UploadAudioQuery>,
    body: Bytes,
) -> Result<impl IntoResponse, ApiError> {
    if body.len() < 256 {
        return Err(ApiError(
            StatusCode::BAD_REQUEST,
            "uploaded audio is empty or too small".to_owned(),
        ));
    }
    let ext = q
        .ext
        .as_deref()
        .and_then(sanitize_ext)
        .unwrap_or_else(|| "webm".to_owned());
    let audio_id = state.next_id("aud");
    let wav_path = state.audio_dir().join(format!("{audio_id}.wav"));

    if ext == "wav" && body.len() >= 44 && &body[0..4] == b"RIFF" {
        tokio::fs::write(&wav_path, &body)
            .await
            .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    } else {
        let tmp_raw = state.uploads_dir().join(format!("{audio_id}.{ext}"));
        tokio::fs::write(&tmp_raw, &body)
            .await
            .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        let res = transcode_audio_to_wav_48k(&tmp_raw, &wav_path).await;
        let _ = tokio::fs::remove_file(&tmp_raw).await;
        res.map_err(|e| ApiError(StatusCode::BAD_REQUEST, e))?;
    }

    let duration_secs = wav_duration_secs(&wav_path).await;
    Ok(Json(AudioReadyResponse {
        audio_url: format!("/v1/studio/audio/{audio_id}"),
        audio_id,
        duration_secs,
        rtf: None,
        voice: None,
        text: None,
    }))
}

async fn handle_get_audio(
    State(state): State<Arc<StudioState>>,
    Path(id): Path<String>,
    req_headers: HeaderMap,
) -> Result<Response, ApiError> {
    let safe = sanitize_id(&id)
        .ok_or_else(|| ApiError(StatusCode::BAD_REQUEST, "invalid audio id".to_owned()))?;
    let path = state.audio_dir().join(format!("{safe}.wav"));
    serve_bytes_with_range(&path, "audio/wav", &req_headers).await
}

async fn handle_studio_render(
    State(state): State<Arc<StudioState>>,
    Json(req): Json<StudioRenderRequest>,
) -> Result<impl IntoResponse, ApiError> {
    let (job, filename) = state
        .spawn_render(req)
        .await
        .map_err(|e| ApiError(StatusCode::BAD_REQUEST, e))?;
    Ok((
        StatusCode::ACCEPTED,
        Json(serde_json::json!({
            "job": job,
            "filename": filename,
        })),
    ))
}

async fn handle_list_jobs(State(state): State<Arc<StudioState>>) -> impl IntoResponse {
    Json(state.list_jobs())
}

async fn handle_get_job(
    State(state): State<Arc<StudioState>>,
    Path(id): Path<String>,
) -> Result<impl IntoResponse, ApiError> {
    state
        .get_job(&id)
        .map(Json)
        .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, format!("job `{id}` not found")))
}

async fn handle_list_outputs(State(state): State<Arc<StudioState>>) -> impl IntoResponse {
    Json(state.list_outputs().await)
}

async fn handle_get_output(
    State(state): State<Arc<StudioState>>,
    Path(filename): Path<String>,
    req_headers: HeaderMap,
) -> Result<Response, ApiError> {
    let safe = sanitize_id(&filename)
        .ok_or_else(|| ApiError(StatusCode::BAD_REQUEST, "invalid filename".to_owned()))?;
    let path = state.outputs_dir().join(&safe);
    let content_type = if safe.ends_with(".mov") {
        "video/quicktime"
    } else {
        "video/mp4"
    };
    serve_bytes_with_range(&path, content_type, &req_headers).await
}

async fn handle_delete_output(
    State(state): State<Arc<StudioState>>,
    Path(filename): Path<String>,
) -> Result<impl IntoResponse, ApiError> {
    let safe = sanitize_id(&filename)
        .ok_or_else(|| ApiError(StatusCode::BAD_REQUEST, "invalid filename".to_owned()))?;
    let path = state.outputs_dir().join(&safe);
    if !path.exists() {
        return Err(ApiError(
            StatusCode::NOT_FOUND,
            format!("clip `{safe}` not found"),
        ));
    }
    let _ = tokio::fs::remove_file(&path).await;
    if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
        let _ = tokio::fs::remove_file(state.outputs_dir().join(format!("{stem}.meta.json"))).await;
    }
    Ok(Json(serde_json::json!({ "deleted": safe })))
}

/// Serves a local media file with HTTP `Range` (`206 Partial Content`) support so Safari and
/// Chrome `<video>` / `<audio>` elements scrub smoothly.
async fn serve_bytes_with_range(
    path: &std::path::Path,
    content_type: &'static str,
    req_headers: &HeaderMap,
) -> Result<Response, ApiError> {
    let data = tokio::fs::read(path)
        .await
        .map_err(|_| ApiError(StatusCode::NOT_FOUND, "media file not found".to_owned()))?;
    let total = data.len();

    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    headers.insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));

    if let Some(range_hdr) = req_headers.get(header::RANGE).and_then(|v| v.to_str().ok())
        && let Some((start, end)) = parse_single_byte_range(range_hdr, total)
    {
        let slice = data[start..=end].to_vec();
        if let Ok(v) = HeaderValue::from_str(&format!("bytes {start}-{end}/{total}")) {
            headers.insert(header::CONTENT_RANGE, v);
        }
        if let Ok(v) = HeaderValue::from_str(&slice.len().to_string()) {
            headers.insert(header::CONTENT_LENGTH, v);
        }
        return Ok((StatusCode::PARTIAL_CONTENT, headers, slice).into_response());
    }

    if let Ok(v) = HeaderValue::from_str(&total.to_string()) {
        headers.insert(header::CONTENT_LENGTH, v);
    }
    Ok((StatusCode::OK, headers, data).into_response())
}

fn parse_single_byte_range(raw: &str, total: usize) -> Option<(usize, usize)> {
    if total == 0 {
        return None;
    }
    let spec = raw.strip_prefix("bytes=")?.split(',').next()?.trim();
    let (s_part, e_part) = spec.split_once('-')?;
    if s_part.is_empty() {
        let suffix = e_part.parse::<usize>().ok()?;
        if suffix == 0 {
            return None;
        }
        let start = total.saturating_sub(suffix);
        return Some((start, total - 1));
    }
    let start = s_part.parse::<usize>().ok()?;
    if start >= total {
        return None;
    }
    let end = if e_part.is_empty() {
        total - 1
    } else {
        e_part.parse::<usize>().ok()?.min(total - 1)
    };
    if end < start {
        return None;
    }
    Some((start, end))
}

const fn default_true() -> bool {
    true
}
