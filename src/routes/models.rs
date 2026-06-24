use axum::{
    extract::{Path, State},
    Json,
};
use serde_json::{json, Value};

use crate::{app::AppState, error::AppError};

pub async fn list(State(state): State<AppState>) -> Result<Json<Value>, AppError> {
    let names = state.client.list_models().await?;
    let data: Vec<Value> = names.iter().map(|id| model_object(id)).collect();
    Ok(Json(json!({ "object": "list", "data": data })))
}

pub async fn get_model(
    State(state): State<AppState>,
    Path(model_id): Path<String>,
) -> Result<Json<Value>, AppError> {
    let names = state.client.list_models().await?;
    if names.iter().any(|n| n == &model_id) {
        return Ok(Json(model_object(&model_id)));
    }
    Err(AppError::ModelNotFound(model_id))
}

fn model_object(id: &str) -> Value {
    json!({
        "id": id,
        "object": "model",
        "created": 0,
        "owned_by": "openai-sdk-tts"
    })
}
