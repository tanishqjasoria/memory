use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum MemoryError {
    #[error("bad request: {0}")]
    BadRequest(String),

    #[error("not found: {0}")]
    NotFound(String),

    #[error("database error: {0}")]
    Db(#[from] rusqlite::Error),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("serialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("embedder error: {0}")]
    Embedder(String),
}

/// Strict visibility tiering enforced BEFORE ranking or graph spreading.
/// Ordering: PublicSafe < WorkSafe < PrivateOnly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Visibility {
    PublicSafe = 0,
    WorkSafe = 1,
    PrivateOnly = 2,
}

impl Visibility {
    pub fn from_str_loose(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "public" | "public_safe" => Some(Self::PublicSafe),
            "work" | "work_safe" => Some(Self::WorkSafe),
            "private" | "private_only" => Some(Self::PrivateOnly),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::PublicSafe => "public_safe",
            Self::WorkSafe => "work_safe",
            Self::PrivateOnly => "private_only",
        }
    }
}

/// 8-type memory taxonomy (aligned with Vellum + appledore), each with its own decay policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryType {
    Episodic,
    Semantic,
    Procedural,
    Emotional,
    Prospective,
    Behavioral,
    Narrative,
    Shared,
}

impl MemoryType {
    pub fn from_str_loose(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "episodic" | "chronicle" | "event" => Some(Self::Episodic),
            "semantic" | "protocol" | "tech" | "tool" | "research" | "book" | "place" => {
                Some(Self::Semantic)
            }
            "procedural" | "workflow" | "routine" | "preference" => Some(Self::Procedural),
            "emotional" | "relationship" | "tension" => Some(Self::Emotional),
            "prospective" | "assumption" | "prediction" | "todo" | "reminder" => {
                Some(Self::Prospective)
            }
            "behavioral" | "pattern" | "understanding" => Some(Self::Behavioral),
            "narrative" | "strategy" | "project" | "decision" | "philosophy" | "era"
            | "identity" => Some(Self::Narrative),
            "shared" => Some(Self::Shared),
            _ => None,
        }
    }

    pub fn from_wiki_dir(dir: &str) -> Self {
        match dir {
            "chronicle" | "events" => Self::Episodic,
            "workflow" | "routines" => Self::Procedural,
            "relationships" | "tensions" => Self::Emotional,
            "experiments" => Self::Prospective,
            "patterns" | "understanding" => Self::Behavioral,
            "strategies" | "projects" | "decisions" | "philosophies" | "eras" | "identities"
            | "meta" | "life" => Self::Narrative,
            _ => Self::Semantic,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Episodic => "episodic",
            Self::Semantic => "semantic",
            Self::Procedural => "procedural",
            Self::Emotional => "emotional",
            Self::Prospective => "prospective",
            Self::Behavioral => "behavioral",
            Self::Narrative => "narrative",
            Self::Shared => "shared",
        }
    }

    /// Half-life / staleness window in days (`None` = zero decay, durable truth).
    pub fn max_age_days(&self) -> Option<f64> {
        match self {
            Self::Narrative | Self::Behavioral | Self::Procedural | Self::Semantic => None,
            Self::Emotional => Some(90.0),
            Self::Episodic | Self::Shared => Some(30.0),
            Self::Prospective => Some(14.0),
        }
    }
}

pub const DEFAULT_SCOPE: &str = "global";

pub fn normalize_scope(raw: &str) -> String {
    let trimmed = raw.trim().to_ascii_lowercase();
    if trimmed.is_empty() {
        DEFAULT_SCOPE.to_string()
    } else {
        trimmed
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryRecord {
    pub id: String,
    pub slug: String,
    pub title: String,
    pub body: String,
    pub summary: String,
    pub memory_type: MemoryType,
    pub visibility: Visibility,
    pub scope: String,
    pub source: String,
    pub tags: Vec<String>,
    pub links: Vec<String>,
    pub valid_from: String,
    pub superseded_by: Option<String>,
    pub reinforced_at: String,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RememberInput {
    pub title: String,
    pub body: String,
    pub memory_type: MemoryType,
    pub visibility: Visibility,
    pub source: String,
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub links: Vec<String>,
    #[serde(default)]
    pub slug: Option<String>,
    #[serde(default)]
    pub valid_from: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecallHit {
    pub id: String,
    pub slug: String,
    pub title: String,
    pub memory_type: MemoryType,
    pub visibility: Visibility,
    pub scope: String,
    pub source: String,
    pub score: f64,
    pub via_hop: u8,
    #[serde(default)]
    pub sim: Option<f64>,
    #[serde(default)]
    pub id_match: bool,
    pub snippet: String,
    pub body: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexReport {
    pub indexed: usize,
    pub pruned: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DedupReport {
    pub scopes_scanned: usize,
    pub active_scanned: usize,
    pub superseded_duplicates: usize,
    pub by_scope: std::collections::HashMap<String, usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContradictionCandidate {
    pub curated_id: String,
    pub curated_slug: String,
    pub curated_title: String,
    pub curated_body: String,
    pub transcript_id: String,
    pub transcript_slug: String,
    pub transcript_title: String,
    pub transcript_body: String,
    pub similarity: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecallResult {
    pub query: String,
    pub channel_scope: Visibility,
    pub filtered_out_count: usize,
    pub used_embeddings: bool,
    pub hits: Vec<RecallHit>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryStats {
    pub total_active: usize,
    pub total_superseded: usize,
    pub total_edges: usize,
    pub total_embeddings: usize,
    pub total_attachments: usize,
    pub by_type: std::collections::HashMap<String, usize>,
    pub by_visibility: std::collections::HashMap<String, usize>,
    pub by_scope: std::collections::HashMap<String, usize>,
}

/// ADR-003: Structured summary persisted alongside raw attachment paths so follow-up
/// turns never lose extracted facts or self-gaslight when binary pixels are stripped.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttachmentSummary {
    pub id: String,
    pub file_path: String,
    pub mime_type: String,
    pub summary: String,
    pub extracted_facts: Vec<String>,
    pub visibility: Visibility,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IngestionWatermark {
    pub source_path: String,
    pub harness: String,
    pub last_line: usize,
    pub last_mtime_secs: i64,
    pub scope: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueueProcedureInput {
    pub title: String,
    pub body: String,
    pub scope: String,
    pub visibility: Visibility,
    pub source: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub supersedes_slug: Option<String>,
    #[serde(default)]
    pub rationale: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PendingProcedure {
    pub id: String,
    pub title: String,
    pub body: String,
    pub scope: String,
    pub visibility: Visibility,
    pub source: String,
    pub tags: Vec<String>,
    pub supersedes_slug: Option<String>,
    pub rationale: String,
    pub status: String,
    pub created_at: String,
    pub decided_at: Option<String>,
}
