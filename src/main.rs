use std::sync::Arc;

use clap::Parser;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt, EnvFilter};

use openai_sdk_tts::{
    app::{create_router, AppState},
    client::TritonTtsClient,
    config::Config,
};

#[tokio::main]
async fn main() {
    let config = Config::parse();

    tracing_subscriber::registry()
        .with(EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .with(tracing_subscriber::fmt::layer())
        .init();

    let client = Arc::new(TritonTtsClient::new(
        config.triton_url.clone(),
        config.request_timeout_secs,
        config.max_retries,
    ));

    tracing::info!(
        triton = %config.triton_url,
        addr = %config.listen_addr,
        tts_model = %config.tts_model_name,
        "starting OmniVoice TTS server"
    );

    let state = AppState {
        client,
        config: Arc::new(config.clone()),
    };

    let router = create_router(state.clone());
    let listener = tokio::net::TcpListener::bind(&state.config.listen_addr)
        .await
        .expect("failed to bind listener");

    axum::serve(listener, router).await.expect("server error");
}
