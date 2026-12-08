pub mod embed;
pub mod engine;
pub mod graph;
pub mod types;

#[cfg(feature = "local-onnx")]
pub use embed::LocalOnnxEmbedder;
pub use embed::{EmbeddingBackend, OpenAiCompatEmbedder};
pub use engine::MemoryEngine;
pub use types::{
    AttachmentSummary, DEFAULT_SCOPE, IndexReport, MemoryError, MemoryRecord, MemoryStats,
    MemoryType, RecallHit, RecallResult, RememberInput, Visibility, normalize_scope,
};
