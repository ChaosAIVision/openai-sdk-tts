use std::time::Duration;

use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use reqwest::Client;
use serde_json::{json, Value};

use crate::error::AppError;
use crate::models::SpeechRequest;

/// Synthesized audio decoded from a Triton inference response.
pub struct SynthesizedAudio {
    pub bytes: Vec<u8>,
    pub mime: String,
}

pub struct TritonTtsClient {
    client: Client,
    triton_url: String,
    timeout: Duration,
    max_retries: u32,
}

impl TritonTtsClient {
    pub fn new(triton_url: String, timeout_secs: u64, max_retries: u32) -> Self {
        let client = Client::builder()
            .pool_max_idle_per_host(10)
            .pool_idle_timeout(Duration::from_secs(90))
            .tcp_keepalive(Duration::from_secs(30))
            .build()
            .expect("failed to build HTTP client");
        Self {
            client,
            triton_url,
            timeout: Duration::from_secs(timeout_secs),
            max_retries,
        }
    }

    fn base(&self) -> &str {
        self.triton_url.trim_end_matches('/')
    }

    fn infer_url(&self, model: &str) -> String {
        format!("{}/v2/models/{}/infer", self.base(), model)
    }

    /// A Triton BYTES input carrying a UTF-8 string verbatim. The omnivoice_tts
    /// python backend reads `text`/`params_json` as plain UTF-8 (it does not
    /// base64-decode), so we must NOT base64-encode them here.
    fn str_input(name: &str, s: &str) -> Value {
        json!({
            "name": name,
            "shape": [1, 1],
            "datatype": "BYTES",
            "data": [[s]]
        })
    }

    fn extract_output(resp: &Value, name: &str) -> Result<String, AppError> {
        let outputs = resp["outputs"]
            .as_array()
            .ok_or_else(|| AppError::Upstream("missing outputs in Triton response".into()))?;
        for out in outputs {
            if out["name"].as_str() != Some(name) {
                continue;
            }
            let data = &out["data"];
            let s = data
                .get(0)
                .and_then(|v| v.as_array().and_then(|a| a.first()))
                .or_else(|| data.get(0))
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    AppError::Upstream(format!("empty or non-string output '{name}'"))
                })?;
            return Ok(s.to_string());
        }
        Err(AppError::Upstream(format!(
            "output '{name}' not found in Triton response"
        )))
    }

    async fn post_infer(&self, model: &str, body: Value) -> Result<Value, AppError> {
        let url = self.infer_url(model);
        let mut attempt = 0u32;
        loop {
            match self
                .client
                .post(&url)
                .json(&body)
                .timeout(self.timeout)
                .send()
                .await
            {
                Ok(resp) => {
                    let status = resp.status().as_u16();
                    if status >= 400 {
                        let text = resp.text().await.unwrap_or_default();
                        return Err(AppError::BackendStatus { status, body: text });
                    }
                    return Ok(resp.json().await?);
                }
                Err(e) if attempt < self.max_retries && (e.is_connect() || e.is_timeout()) => {
                    attempt += 1;
                    tokio::time::sleep(Duration::from_millis(100 * (1u64 << attempt))).await;
                    tracing::warn!(model, attempt, "retrying triton infer");
                }
                Err(e) => return Err(AppError::Backend(e)),
            }
        }
    }

    /// Synthesize speech from `req.input` in the requested cloned voice/format.
    pub async fn synthesize(
        &self,
        model: &str,
        req: &SpeechRequest,
        voice: &str,
        response_format: &str,
    ) -> Result<SynthesizedAudio, AppError> {
        let params = json!({
            "voice": voice,
            "language": req.language,
            "speed": req.speed,
            "num_step": req.num_step,
            "response_format": response_format,
        });
        let cfg = serde_json::to_string(&params).unwrap();

        let resp = self
            .post_infer(
                model,
                json!({
                    "inputs": [
                        Self::str_input("text", &req.input),
                        Self::str_input("params_json", &cfg),
                    ],
                    "outputs": [{"name": "audio_b64"}, {"name": "meta_json"}]
                }),
            )
            .await?;

        let b64 = Self::extract_output(&resp, "audio_b64")?;
        let bytes = BASE64
            .decode(b64.trim())
            .map_err(|e| AppError::Upstream(format!("invalid base64 audio: {e}")))?;

        let mime = Self::extract_output(&resp, "meta_json")
            .ok()
            .and_then(|m| serde_json::from_str::<Value>(&m).ok())
            .and_then(|m| m["mime"].as_str().map(str::to_string))
            .unwrap_or_else(|| "audio/wav".to_string());

        Ok(SynthesizedAudio { bytes, mime })
    }

    pub async fn list_models(&self) -> Result<Vec<String>, AppError> {
        let url = format!("{}/v2/repository/index", self.base());
        match self
            .client
            .post(&url)
            .json(&json!({"ready": true}))
            .timeout(Duration::from_secs(10))
            .send()
            .await
        {
            Ok(resp) if resp.status().is_success() => {
                let models: Vec<Value> = resp.json().await?;
                let mut names: Vec<String> = models
                    .iter()
                    .filter_map(|m| m["name"].as_str().map(str::to_string))
                    .collect();
                names.extend(Self::public_aliases().iter().copied().map(String::from));
                Ok(names)
            }
            _ => Ok(Self::known_models()),
        }
    }

    fn known_models() -> Vec<String> {
        let mut names = vec!["omnivoice_tts".to_string()];
        names.extend(Self::public_aliases().iter().copied().map(String::from));
        names
    }

    /// OpenAI-facing aliases so SDK callers can use familiar `model` strings.
    fn public_aliases() -> &'static [&'static str] {
        &["tts-1", "tts-1-hd", "omnivoice"]
    }

    pub async fn is_reachable(&self) -> bool {
        let url = format!("{}/v2/health/ready", self.base());
        self.client
            .get(&url)
            .timeout(Duration::from_secs(3))
            .send()
            .await
            .map(|r| r.status().is_success())
            .unwrap_or(false)
    }
}
