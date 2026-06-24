use std::{collections::HashSet, sync::Arc};

use axum::{
    body::Body,
    extract::Request,
    http::StatusCode,
    middleware::Next,
    response::{IntoResponse, Response},
    Json,
};
use serde_json::json;

pub async fn api_key_auth(
    allowed_keys: axum::extract::State<Arc<HashSet<String>>>,
    req: Request<Body>,
    next: Next,
) -> Response {
    // Health check is always open.
    if req.uri().path() == "/health" {
        return next.run(req).await;
    }

    // No keys configured → auth disabled.
    if allowed_keys.is_empty() {
        return next.run(req).await;
    }

    let token = req
        .headers()
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "));

    match token {
        Some(key) if allowed_keys.contains(key) => next.run(req).await,
        Some(_) => unauthorized("Invalid API key"),
        None => unauthorized("Missing Authorization header"),
    }
}

fn unauthorized(msg: &str) -> Response {
    let body = json!({
        "error": {
            "message": msg,
            "type": "invalid_request_error",
            "param": null,
            "code": "invalid_api_key"
        }
    });
    (StatusCode::UNAUTHORIZED, Json(body)).into_response()
}
