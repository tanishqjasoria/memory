use crate::config::{ConfigError, LlmConfig, resolve_secret};
use serde_json::{Value, json};
use std::process::Stdio;
use std::time::Duration;
use thiserror::Error;
use tokio::io::AsyncWriteExt;
use tokio::process::Command;

#[derive(Debug, Error)]
pub enum LlmError {
    #[error("llm backend is disabled")]
    Disabled,
    #[error("llm request timed out after {0}s")]
    Timeout(u64),
    #[error("llm process failed (exit {code:?}): {stderr}")]
    ProcessFailed { code: Option<i32>, stderr: String },
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("http error: {0}")]
    Http(String),
    #[error("invalid response: {0}")]
    InvalidResponse(String),
}

#[derive(Clone)]
pub enum LlmBackend {
    None,
    Cli(CliLlmBackend),
    OpenAiCompat(OpenAiCompatLlmBackend),
}

#[derive(Clone)]
pub struct CliLlmBackend {
    pub command: String,
    pub args: Vec<String>,
    pub timeout: Duration,
}

#[derive(Clone)]
pub struct OpenAiCompatLlmBackend {
    http: reqwest::Client,
    pub api_base: String,
    pub api_key: String,
    pub model: String,
}

impl LlmBackend {
    pub fn from_config(cfg: &LlmConfig) -> Result<Self, ConfigError> {
        let timeout = Duration::from_secs(cfg.timeout_secs.max(5));
        match cfg.backend.trim().to_ascii_lowercase().as_str() {
            "none" | "" => Ok(Self::None),
            "cli" | "claude" | "pi" => {
                if cfg.command.trim().is_empty() {
                    return Err(ConfigError::Invalid("llm.command cannot be empty".into()));
                }
                Ok(Self::Cli(CliLlmBackend {
                    command: cfg.command.clone(),
                    args: cfg.args.clone(),
                    timeout,
                }))
            }
            "openai_compat" | "venice" | "openai" => {
                let api_base = cfg
                    .api_base
                    .clone()
                    .ok_or_else(|| ConfigError::Invalid("llm.api_base is required".into()))?;
                let api_key_raw = cfg
                    .api_key
                    .as_deref()
                    .ok_or_else(|| ConfigError::Invalid("llm.api_key is required".into()))?;
                let api_key = resolve_secret(api_key_raw)?;
                let model = cfg
                    .model
                    .clone()
                    .ok_or_else(|| ConfigError::Invalid("llm.model is required".into()))?;
                let http = reqwest::Client::builder()
                    .timeout(timeout)
                    .build()
                    .map_err(|e| {
                        ConfigError::Invalid(format!("failed to build llm client: {e}"))
                    })?;
                Ok(Self::OpenAiCompat(OpenAiCompatLlmBackend {
                    http,
                    api_base,
                    api_key,
                    model,
                }))
            }
            other => Err(ConfigError::Invalid(format!(
                "unknown llm backend '{other}'"
            ))),
        }
    }

    pub fn is_enabled(&self) -> bool {
        !matches!(self, Self::None)
    }

    pub async fn complete(&self, system: &str, prompt: &str) -> Result<String, LlmError> {
        match self {
            Self::None => Err(LlmError::Disabled),
            Self::Cli(cli) => cli.complete(system, prompt).await,
            Self::OpenAiCompat(api) => api.complete(system, prompt).await,
        }
    }
}

impl CliLlmBackend {
    pub async fn complete(&self, system: &str, prompt: &str) -> Result<String, LlmError> {
        let mut child = Command::new(&self.command)
            .args(&self.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;

        let combined = if system.trim().is_empty() {
            prompt.to_string()
        } else {
            format!("{system}\n\n{prompt}")
        };

        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(combined.as_bytes()).await?;
            stdin.shutdown().await?;
        }

        let output = tokio::time::timeout(self.timeout, child.wait_with_output())
            .await
            .map_err(|_| LlmError::Timeout(self.timeout.as_secs()))??;

        if !output.status.success() {
            return Err(LlmError::ProcessFailed {
                code: output.status.code(),
                stderr: String::from_utf8_lossy(&output.stderr).trim().to_string(),
            });
        }

        let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
        if text.is_empty() {
            return Err(LlmError::InvalidResponse(
                "cli returned empty stdout".into(),
            ));
        }
        Ok(text)
    }
}

impl OpenAiCompatLlmBackend {
    pub async fn complete(&self, system: &str, prompt: &str) -> Result<String, LlmError> {
        let url = format!("{}/chat/completions", self.api_base.trim_end_matches('/'));
        let mut messages = Vec::new();
        if !system.trim().is_empty() {
            messages.push(json!({ "role": "system", "content": system }));
        }
        messages.push(json!({ "role": "user", "content": prompt }));

        let resp = self
            .http
            .post(url)
            .bearer_auth(&self.api_key)
            .json(&json!({
                "model": self.model,
                "messages": messages,
                "temperature": 0.1,
            }))
            .send()
            .await
            .map_err(|e| LlmError::Http(e.to_string()))?;

        let status = resp.status();
        let raw = resp
            .text()
            .await
            .map_err(|e| LlmError::Http(e.to_string()))?;
        if !status.is_success() {
            let preview: String = raw.chars().take(400).collect();
            return Err(LlmError::Http(format!("upstream {status}: {preview}")));
        }

        let body: Value = serde_json::from_str(&raw)
            .map_err(|e| LlmError::InvalidResponse(format!("json parse error: {e}")))?;
        let content = body["choices"][0]["message"]["content"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                LlmError::InvalidResponse("missing choices[0].message.content".into())
            })?;
        Ok(content.to_string())
    }
}
