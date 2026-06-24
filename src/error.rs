use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use serde_json::json;

#[derive(Debug, thiserror::Error)]
pub enum AppError {
    #[error("backend error: {0}")]
    Backend(#[from] reqwest::Error),

    #[error("backend returned {status}: {body}")]
    BackendStatus { status: u16, body: String },

    #[error("invalid request: {0}")]
    BadRequest(String),

    #[error("model not found: {0}")]
    ModelNotFound(String),

    #[error("upstream returned malformed response: {0}")]
    Upstream(String),
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        let (status, error_type) = match &self {
            AppError::Backend(_) => (StatusCode::BAD_GATEWAY, "backend_error"),
            AppError::BackendStatus { status, .. } => {
                let sc = StatusCode::from_u16(*status).unwrap_or(StatusCode::BAD_GATEWAY);
                (sc, "backend_error")
            }
            AppError::BadRequest(_) => (StatusCode::BAD_REQUEST, "invalid_request_error"),
            AppError::ModelNotFound(_) => (StatusCode::NOT_FOUND, "model_not_found"),
            AppError::Upstream(_) => (StatusCode::BAD_GATEWAY, "backend_error"),
        };

        let body = json!({
            "error": {
                "message": self.to_string(),
                "type": error_type,
                "param": null,
                "code": null
            }
        });

        (status, Json(body)).into_response()
    }
}
