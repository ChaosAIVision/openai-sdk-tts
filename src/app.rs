use std::{collections::HashSet, sync::Arc};

use axum::{
    extract::DefaultBodyLimit,
    middleware,
    routing::{get, post},
    Router,
};
use tower_http::{cors::CorsLayer, trace::TraceLayer};

use crate::{
    client::TritonTtsClient,
    config::Config,
    middleware::auth::api_key_auth,
    routes::{health, models, speech},
};

#[derive(Clone)]
pub struct AppState {
    pub client: Arc<TritonTtsClient>,
    pub config: Arc<Config>,
}

pub fn create_router(state: AppState) -> Router {
    let max_body = state.config.max_body_size_mb * 1024 * 1024;

    let allowed_keys: Arc<HashSet<String>> = Arc::new(
        state
            .config
            .api_keys
            .iter()
            .filter(|k| !k.is_empty())
            .cloned()
            .collect(),
    );

    if allowed_keys.is_empty() {
        tracing::warn!("API_KEYS not configured — authentication is disabled");
    } else {
        tracing::info!(count = allowed_keys.len(), "API key authentication enabled");
    }

    Router::new()
        .route("/health", get(health::check))
        .route("/v1/models", get(models::list))
        .route("/v1/models/:model_id", get(models::get_model))
        .route("/v1/audio/speech", post(speech::create))
        .layer(middleware::from_fn_with_state(allowed_keys, api_key_auth))
        .with_state(state)
        .layer(DefaultBodyLimit::max(max_body as usize))
        .layer(CorsLayer::permissive())
        .layer(TraceLayer::new_for_http())
}
