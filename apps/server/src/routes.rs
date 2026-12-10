//! Axum HTTP router for `lipsync-rs-server`.

use axum::{
    Json, Router,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde::Serialize;

use crate::actor::{GpuActorHandle, PrepareRequest, RenderRequest};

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

/// Builds the HTTP v1 API router backed by the dedicated MLX GPU actor.
pub fn build_router(actor: GpuActorHandle) -> Router {
    Router::new()
        .route("/v1/health", get(handle_health))
        .route("/v1/prepare", post(handle_prepare))
        .route("/v1/render", post(handle_render))
        .route("/v1/unload", post(handle_unload))
        .with_state(actor)
}

async fn handle_health(State(actor): State<GpuActorHandle>) -> Result<impl IntoResponse, ApiError> {
    let resp = actor
        .health()
        .await
        .map_err(|e| ApiError(StatusCode::SERVICE_UNAVAILABLE, e))?;
    Ok(Json(resp))
}

async fn handle_prepare(
    State(actor): State<GpuActorHandle>,
    Json(req): Json<PrepareRequest>,
) -> Result<impl IntoResponse, ApiError> {
    let manifest = actor
        .prepare(req)
        .await
        .map_err(|e| ApiError(StatusCode::BAD_REQUEST, e))?;
    Ok(Json(manifest))
}

async fn handle_render(
    State(actor): State<GpuActorHandle>,
    Json(req): Json<RenderRequest>,
) -> Result<impl IntoResponse, ApiError> {
    let stats = actor
        .render(req)
        .await
        .map_err(|e| ApiError(StatusCode::BAD_REQUEST, e))?;
    Ok(Json(stats))
}

async fn handle_unload(State(actor): State<GpuActorHandle>) -> Result<impl IntoResponse, ApiError> {
    let resp = actor
        .unload()
        .await
        .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    Ok(Json(resp))
}
