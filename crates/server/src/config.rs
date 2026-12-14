use melange_memory::{
    DEFAULT_SCOPE, EmbeddingBackend, OpenAiCompatEmbedder, Visibility, normalize_scope,
};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("toml parse error: {0}")]
    Toml(#[from] toml::de::Error),
    #[error("invalid config: {0}")]
    Invalid(String),
    #[error("missing environment variable '{0}'")]
    MissingEnv(String),
}

#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    #[serde(default)]
    pub server: ServerConfig,
    #[serde(default)]
    pub embeddings: EmbeddingsConfig,
    #[serde(default)]
    pub llm: LlmConfig,
    #[serde(default)]
    pub sources: Vec<SourceConfig>,
    #[serde(default)]
    pub transcript_sources: Vec<TranscriptSourceConfig>,
    #[serde(default)]
    pub policies: HashMap<String, PolicyConfig>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ServerConfig {
    #[serde(default = "default_host")]
    pub host: String,
    #[serde(default = "default_port")]
    pub port: u16,
    #[serde(default = "default_db_path")]
    pub db_path: String,
    #[serde(default)]
    pub vault_dir: Option<String>,
    #[serde(default)]
    pub auth_token: Option<String>,
    #[serde(default = "default_index_on_startup")]
    pub index_on_startup: bool,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: default_host(),
            port: default_port(),
            db_path: default_db_path(),
            vault_dir: None,
            auth_token: None,
            index_on_startup: default_index_on_startup(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct EmbeddingsConfig {
    #[serde(default = "default_embed_backend")]
    pub backend: String,
    #[serde(default)]
    pub cache_dir: Option<String>,
    #[serde(default)]
    pub api_base: Option<String>,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
}

impl Default for EmbeddingsConfig {
    fn default() -> Self {
        Self {
            backend: default_embed_backend(),
            cache_dir: None,
            api_base: None,
            api_key: None,
            model: None,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct LlmConfig {
    #[serde(default = "default_llm_backend")]
    pub backend: String,
    #[serde(default = "default_cli_command")]
    pub command: String,
    #[serde(default = "default_cli_args")]
    pub args: Vec<String>,
    #[serde(default = "default_llm_timeout_secs")]
    pub timeout_secs: u64,
    #[serde(default)]
    pub api_base: Option<String>,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            backend: default_llm_backend(),
            command: default_cli_command(),
            args: default_cli_args(),
            timeout_secs: default_llm_timeout_secs(),
            api_base: None,
            api_key: None,
            model: None,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct SourceConfig {
    pub name: String,
    pub path: String,
    #[serde(default = "default_scope")]
    pub scope: String,
    #[serde(default = "default_visibility_str")]
    pub visibility: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TranscriptSourceConfig {
    pub name: String,
    pub harness: String,
    pub path: String,
    #[serde(default = "default_scope")]
    pub scope: String,
    #[serde(default)]
    pub allowed_scopes: Vec<String>,
    #[serde(default = "default_visibility_str")]
    pub visibility: String,
    #[serde(default)]
    pub path_filter: Option<String>,
    #[serde(default = "default_min_turns")]
    pub min_turns: usize,
    #[serde(default)]
    pub max_per_run: Option<usize>,
    #[serde(default)]
    pub extract_procedures: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PolicyConfig {
    #[serde(default = "default_visibility_str")]
    pub visibility: String,
    #[serde(default)]
    pub read_scopes: Vec<String>,
    #[serde(default = "default_scope")]
    pub write_scope: String,
    #[serde(default)]
    pub allow_admin: bool,
    #[serde(default)]
    pub auth_token: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ResolvedPolicy {
    pub name: String,
    pub visibility: Visibility,
    pub read_scopes: Vec<String>,
    pub write_scope: String,
    pub allow_admin: bool,
}

impl Config {
    pub fn load(path: &Path) -> Result<Self, ConfigError> {
        let raw = std::fs::read_to_string(path)?;
        let cfg: Self = toml::from_str(&raw)?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        for src in &self.sources {
            if src.name.trim().is_empty() {
                return Err(ConfigError::Invalid("source name cannot be empty".into()));
            }
            if Visibility::from_str_loose(&src.visibility).is_none() {
                return Err(ConfigError::Invalid(format!(
                    "invalid visibility '{}' on source '{}'",
                    src.visibility, src.name
                )));
            }
        }
        for ts in &self.transcript_sources {
            if ts.name.trim().is_empty() {
                return Err(ConfigError::Invalid(
                    "transcript source name cannot be empty".into(),
                ));
            }
            if crate::transcripts::Harness::from_str_loose(&ts.harness).is_none() {
                return Err(ConfigError::Invalid(format!(
                    "invalid harness '{}' on transcript source '{}'",
                    ts.harness, ts.name
                )));
            }
            if Visibility::from_str_loose(&ts.visibility).is_none() {
                return Err(ConfigError::Invalid(format!(
                    "invalid visibility '{}' on transcript source '{}'",
                    ts.visibility, ts.name
                )));
            }
        }
        for (name, policy) in &self.policies {
            if Visibility::from_str_loose(&policy.visibility).is_none() {
                return Err(ConfigError::Invalid(format!(
                    "invalid visibility '{}' on policy '{}'",
                    policy.visibility, name
                )));
            }
        }
        Ok(())
    }

    pub fn db_path(&self) -> PathBuf {
        expand_tilde(&self.server.db_path)
    }

    pub fn vault_dir(&self) -> Option<PathBuf> {
        self.server.vault_dir.as_deref().map(expand_tilde)
    }

    pub fn resolve_auth_token(&self) -> Result<Option<String>, ConfigError> {
        match &self.server.auth_token {
            Some(raw) => resolve_secret(raw).map(Some),
            None => Ok(None),
        }
    }

    pub fn resolve_policy(&self, name: &str) -> Result<ResolvedPolicy, ConfigError> {
        if let Some(p) = self.policies.get(name) {
            let visibility = Visibility::from_str_loose(&p.visibility).ok_or_else(|| {
                ConfigError::Invalid(format!("invalid visibility '{}'", p.visibility))
            })?;
            let read_scopes = p
                .read_scopes
                .iter()
                .map(|s| normalize_scope(s))
                .collect::<Vec<_>>();
            return Ok(ResolvedPolicy {
                name: name.to_string(),
                visibility,
                read_scopes,
                write_scope: normalize_scope(&p.write_scope),
                allow_admin: p.allow_admin || name == "default",
            });
        }
        if name == "default" {
            return Ok(ResolvedPolicy {
                name: "default".to_string(),
                visibility: Visibility::PrivateOnly,
                read_scopes: Vec::new(),
                write_scope: DEFAULT_SCOPE.to_string(),
                allow_admin: true,
            });
        }
        Err(ConfigError::Invalid(format!("unknown policy '{name}'")))
    }

    pub fn has_policy_tokens(&self) -> bool {
        self.policies.values().any(|p| p.auth_token.is_some())
    }

    pub fn resolve_policy_by_token(
        &self,
        bearer: &str,
    ) -> Result<Option<ResolvedPolicy>, ConfigError> {
        for (name, p) in &self.policies {
            if let Some(raw) = &p.auth_token
                && resolve_secret(raw)? == bearer
            {
                return self.resolve_policy(name).map(Some);
            }
        }
        Ok(None)
    }

    pub fn build_embedding_backend(&self) -> Result<EmbeddingBackend, ConfigError> {
        match self.embeddings.backend.trim().to_ascii_lowercase().as_str() {
            "none" | "" => Ok(EmbeddingBackend::None),
            "openai_compat" | "venice" | "openai" => {
                let api_base = self.embeddings.api_base.clone().ok_or_else(|| {
                    ConfigError::Invalid("embeddings.api_base is required".into())
                })?;
                let api_key_raw =
                    self.embeddings.api_key.as_deref().ok_or_else(|| {
                        ConfigError::Invalid("embeddings.api_key is required".into())
                    })?;
                let api_key = resolve_secret(api_key_raw)?;
                let model =
                    self.embeddings.model.clone().ok_or_else(|| {
                        ConfigError::Invalid("embeddings.model is required".into())
                    })?;
                let embedder = OpenAiCompatEmbedder::new(api_base, api_key, model)
                    .map_err(|e| ConfigError::Invalid(e.to_string()))?;
                Ok(EmbeddingBackend::OpenAiCompat(embedder))
            }
            "local_onnx" | "onnx" => {
                build_local_onnx_embedder(self.embeddings.cache_dir.as_deref())
            }
            other => Err(ConfigError::Invalid(format!(
                "unknown embeddings backend '{other}'"
            ))),
        }
    }
}

#[cfg(feature = "local-onnx")]
fn build_local_onnx_embedder(cache_dir: Option<&str>) -> Result<EmbeddingBackend, ConfigError> {
    let dir = cache_dir.map(expand_tilde);
    let embedder = melange_memory::LocalOnnxEmbedder::try_new(dir)
        .map_err(|e| ConfigError::Invalid(e.to_string()))?;
    Ok(EmbeddingBackend::LocalOnnx(std::sync::Arc::new(embedder)))
}

#[cfg(not(feature = "local-onnx"))]
fn build_local_onnx_embedder(_cache_dir: Option<&str>) -> Result<EmbeddingBackend, ConfigError> {
    Err(ConfigError::Invalid(
        "local_onnx embeddings require building memory-server with --features local-onnx".into(),
    ))
}

pub fn resolve_secret(raw: &str) -> Result<String, ConfigError> {
    if let Some(var) = raw.strip_prefix("env:") {
        let key = var.trim();
        std::env::var(key).map_err(|_| ConfigError::MissingEnv(key.to_string()))
    } else {
        Ok(raw.to_string())
    }
}

pub fn expand_tilde(path: &str) -> PathBuf {
    if let Some(rest) = path.strip_prefix("~/")
        && let Ok(home) = std::env::var("HOME")
    {
        return PathBuf::from(home).join(rest);
    }
    if path == "~"
        && let Ok(home) = std::env::var("HOME")
    {
        return PathBuf::from(home);
    }
    PathBuf::from(path)
}

fn default_host() -> String {
    "127.0.0.1".into()
}

fn default_port() -> u16 {
    6789
}

fn default_db_path() -> String {
    "~/.local/share/memory/memory.db".into()
}

fn default_index_on_startup() -> bool {
    true
}

fn default_embed_backend() -> String {
    "none".into()
}

fn default_llm_backend() -> String {
    "none".into()
}

fn default_cli_command() -> String {
    "claude".into()
}

fn default_cli_args() -> Vec<String> {
    vec![
        "-p".into(),
        "--restricted".into(),
        "--no-session-persistence".into(),
        "--disable-slash-commands".into(),
        "--tools".into(),
        String::new(),
        "--output-format".into(),
        "text".into(),
    ]
}

fn default_llm_timeout_secs() -> u64 {
    120
}

fn default_scope() -> String {
    DEFAULT_SCOPE.into()
}

fn default_visibility_str() -> String {
    "work_safe".into()
}

fn default_min_turns() -> usize {
    2
}
