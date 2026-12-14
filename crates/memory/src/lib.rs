pub mod embed;
pub mod engine;
pub mod graph;
pub mod types;

#[cfg(feature = "local-onnx")]
pub use embed::LocalOnnxEmbedder;
pub use embed::{EmbeddingBackend, OpenAiCompatEmbedder};
pub use engine::{MemoryEngine, query_content_terms};
pub use types::{
    AttachmentSummary, ContradictionCandidate, DEFAULT_SCOPE, DedupReport, IndexReport,
    IngestionWatermark, MemoryError, MemoryRecord, MemoryStats, MemoryType, PendingProcedure,
    QueueProcedureInput, RecallHit, RecallResult, RememberInput, Visibility, normalize_scope,
};
