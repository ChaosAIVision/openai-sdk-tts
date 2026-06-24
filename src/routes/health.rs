use axum::{extract::State, Json};
use serde_json::{json, Value};

use crate::app::AppState;

pub async fn check(State(state): State<AppState>) -> Json<Value> {
    let triton_status = if state.client.is_reachable().await {
        "reachable"
    } else {
        "unreachable"
    };

    Json(json!({
        "status": "ok",
        "triton": triton_status,
        "tts_model": state.config.tts_model_name.clone(),
    }))
}
