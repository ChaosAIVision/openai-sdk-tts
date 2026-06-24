use clap::Parser;

#[derive(Debug, Clone, Parser)]
#[command(
    name = "tts-server",
    about = "OpenAI-compatible text-to-speech wrapper for OmniVoice on Triton"
)]
pub struct Config {
    #[arg(long, env = "TRITON_URL", default_value = "http://localhost:8000")]
    pub triton_url: String,

    #[arg(long, env = "LISTEN_ADDR", default_value = "0.0.0.0:8080")]
    pub listen_addr: String,

    #[arg(long, env = "REQUEST_TIMEOUT_SECS", default_value_t = 300)]
    pub request_timeout_secs: u64,

    #[arg(long, env = "MAX_RETRIES", default_value_t = 3)]
    pub max_retries: u32,

    #[arg(long, env = "MAX_BODY_SIZE_MB", default_value_t = 10)]
    pub max_body_size_mb: u64,

    /// Triton model name backing text-to-speech.
    #[arg(long, env = "TTS_MODEL_NAME", default_value = "omnivoice_tts")]
    pub tts_model_name: String,

    /// Voice used when a request omits `voice`.
    #[arg(long, env = "DEFAULT_VOICE", default_value = "son-tung")]
    pub default_voice: String,

    /// Audio container returned when a request omits `response_format`.
    #[arg(long, env = "DEFAULT_RESPONSE_FORMAT", default_value = "wav")]
    pub default_response_format: String,

    /// Comma-separated list of allowed API keys. Empty disables auth.
    #[arg(long, env = "API_KEYS", value_delimiter = ',', default_value = "")]
    pub api_keys: Vec<String>,
}
