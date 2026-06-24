use axum::{
    extract::State,
    http::header,
    response::{IntoResponse, Response},
    Json,
};

use crate::{app::AppState, error::AppError, models::SpeechRequest};

/// `POST /v1/audio/speech` — OpenAI-compatible text-to-speech.
///
/// Maps the request onto the `omnivoice_tts` Triton model (voice cloning) and
/// streams back the synthesized audio bytes with the matching content type.
pub async fn create(
    State(state): State<AppState>,
    Json(req): Json<SpeechRequest>,
) -> Result<Response, AppError> {
    if req.input.trim().is_empty() {
        return Err(AppError::BadRequest("'input' must not be empty".into()));
    }

    let voice = req
        .voice
        .clone()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| state.config.default_voice.clone());

    let response_format = req
        .response_format
        .clone()
        .filter(|f| !f.trim().is_empty())
        .unwrap_or_else(|| state.config.default_response_format.clone());

    let audio = state
        .client
        .synthesize(&state.config.tts_model_name, &req, &voice, &response_format)
        .await?;

    Ok((
        [
            (header::CONTENT_TYPE, audio.mime),
            (header::CACHE_CONTROL, "no-store".to_string()),
        ],
        audio.bytes,
    )
        .into_response())
}
