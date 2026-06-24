use serde::{Deserialize, Serialize};

/// OpenAI `POST /v1/audio/speech` request body.
///
/// `voice`, `response_format` and `speed` are optional here (OpenAI marks
/// `voice` required); when omitted the server falls back to configured
/// defaults. `language` and `num_step` are OmniVoice-specific extensions.
#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct SpeechRequest {
    pub model: String,
    pub input: String,
    #[serde(default)]
    pub voice: Option<String>,
    #[serde(default)]
    pub response_format: Option<String>,
    #[serde(default)]
    pub speed: Option<f32>,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub num_step: Option<u32>,
}
