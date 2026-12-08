use crate::types::MemoryError;
use serde_json::{Value, json};
#[cfg(feature = "local-onnx")]
use std::path::PathBuf;
#[cfg(feature = "local-onnx")]
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Upper bound on one embedding request. Query embedding runs before every chat turn, so a
/// hung provider must fall back to BM25-only recall instead of stalling the reply.
const EMBED_REQUEST_TIMEOUT: Duration = Duration::from_secs(5);

/// Async OpenAI-compatible `/v1/embeddings` client (works with Venice `text-embedding-bge-m3`,
/// OpenAI `text-embedding-3-small`, or local Ollama `/v1/embeddings`).
#[derive(Clone)]
pub struct OpenAiCompatEmbedder {
    http: reqwest::Client,
    pub api_base: String,
    pub api_key: String,
    pub model: String,
}

impl OpenAiCompatEmbedder {
    pub fn new(api_base: String, api_key: String, model: String) -> Result<Self, MemoryError> {
        let http = reqwest::Client::builder()
            .timeout(EMBED_REQUEST_TIMEOUT)
            .build()
            .map_err(|e| MemoryError::Embedder(format!("failed to build embedding client: {e}")))?;
        Ok(Self {
            http,
            api_base,
            api_key,
            model,
        })
    }

    pub async fn embed_async(&self, text: &str) -> Result<Vec<f32>, MemoryError> {
        let trimmed: String = text.chars().take(6000).collect();
        let url = format!("{}/embeddings", self.api_base.trim_end_matches('/'));
        let resp = self
            .http
            .post(url)
            .bearer_auth(&self.api_key)
            .json(&json!({
                "model": self.model,
                "input": trimmed,
            }))
            .send()
            .await
            .map_err(|e| MemoryError::Embedder(format!("http error: {e}")))?;

        let status = resp.status();
        let raw = resp
            .text()
            .await
            .map_err(|e| MemoryError::Embedder(format!("body read error: {e}")))?;
        if !status.is_success() {
            let preview: String = raw.chars().take(400).collect();
            return Err(MemoryError::Embedder(format!(
                "upstream {status}: {preview}"
            )));
        }
        let body: Value = serde_json::from_str(&raw)
            .map_err(|e| MemoryError::Embedder(format!("json parse error: {e}")))?;

        let arr = body["data"][0]["embedding"]
            .as_array()
            .ok_or_else(|| MemoryError::Embedder("missing data[0].embedding array".into()))?;
        let vec: Vec<f32> = arr
            .iter()
            .filter_map(|v| v.as_f64().map(|f| f as f32))
            .collect();
        if vec.is_empty() {
            return Err(MemoryError::Embedder(
                "empty embedding vector returned".into(),
            ));
        }
        Ok(vec)
    }
}

/// 100% offline local ONNX embedder (`fastembed`, quantized `BGESmallENV15Q`, ~33MB cached locally).
#[cfg(feature = "local-onnx")]
pub struct LocalOnnxEmbedder {
    model_name: String,
    inner: Mutex<fastembed::TextEmbedding>,
}

#[cfg(feature = "local-onnx")]
impl LocalOnnxEmbedder {
    pub fn try_new(cache_dir: Option<PathBuf>) -> Result<Self, MemoryError> {
        let mut opts = fastembed::TextInitOptions::new(fastembed::EmbeddingModel::BGESmallENV15Q)
            .with_show_download_progress(true);
        if let Some(dir) = cache_dir {
            std::fs::create_dir_all(&dir)?;
            opts = opts.with_cache_dir(dir);
        }
        let inner = fastembed::TextEmbedding::try_new(opts)
            .map_err(|e| MemoryError::Embedder(format!("fastembed init failed: {e}")))?;
        Ok(Self {
            model_name: "local-onnx:bge-small-en-v1.5-q".into(),
            inner: Mutex::new(inner),
        })
    }

    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    pub fn embed_blocking(&self, text: &str) -> Result<Vec<f32>, MemoryError> {
        let trimmed: String = text.chars().take(4000).collect();
        let mut guard = self.inner.lock().expect("fastembed lock poisoned");
        let mut vecs = guard
            .embed(vec![trimmed], None)
            .map_err(|e| MemoryError::Embedder(format!("fastembed embed failed: {e}")))?;
        vecs.pop()
            .ok_or_else(|| MemoryError::Embedder("fastembed returned no vector".into()))
    }
}

/// Runtime-selectable embedding backend shared across `MemoryEngine`, `AgentRuntime`, and `lifeos`.
#[derive(Clone)]
pub enum EmbeddingBackend {
    None,
    OpenAiCompat(OpenAiCompatEmbedder),
    #[cfg(feature = "local-onnx")]
    LocalOnnx(Arc<LocalOnnxEmbedder>),
}

impl EmbeddingBackend {
    pub fn is_enabled(&self) -> bool {
        !matches!(self, Self::None)
    }

    pub fn model_name(&self) -> &str {
        match self {
            Self::None => "none",
            Self::OpenAiCompat(e) => &e.model,
            #[cfg(feature = "local-onnx")]
            Self::LocalOnnx(e) => e.model_name(),
        }
    }

    pub async fn embed(&self, text: &str) -> Result<Option<Vec<f32>>, MemoryError> {
        if text.trim().is_empty() {
            return Ok(None);
        }
        match self {
            Self::None => Ok(None),
            Self::OpenAiCompat(e) => e.embed_async(text).await.map(Some),
            #[cfg(feature = "local-onnx")]
            Self::LocalOnnx(e) => {
                let emb = Arc::clone(e);
                let owned = text.to_string();
                let vec = tokio::task::spawn_blocking(move || emb.embed_blocking(&owned))
                    .await
                    .map_err(|err| {
                        MemoryError::Embedder(format!("spawn_blocking join error: {err}"))
                    })??;
                Ok(Some(vec))
            }
        }
    }
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom == 0.0 { 0.0 } else { dot / denom }
}

pub fn encode_f32_le(vec: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vec.len() * 4);
    for &v in vec {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn decode_f32_le(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}
