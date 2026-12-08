use crate::llm::LlmError;
use crate::mcp::AppState;
use crate::transcripts::{
    Harness, discover_transcripts, parse_transcript, render_transcript_for_llm,
};
use chrono::Utc;
use melange_memory::{
    IngestionWatermark, MemoryError, MemoryType, QueueProcedureInput, RememberInput, Visibility,
    normalize_scope,
};
use serde::{Deserialize, Serialize};
use std::path::Path;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ConsolidateError {
    #[error("memory error: {0}")]
    Memory(#[from] MemoryError),
    #[error("llm error: {0}")]
    Llm(#[from] LlmError),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json parse error: {0}")]
    Json(String),
}

#[derive(Debug, Clone)]
pub struct ReplayOptions {
    pub harness: Harness,
    pub path: std::path::PathBuf,
    pub scope: String,
    pub visibility: Visibility,
    pub path_filter: Option<String>,
    pub limit: Option<usize>,
    pub min_turns: usize,
    pub dry_run: bool,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct ReplayReport {
    pub files_scanned: usize,
    pub files_processed: usize,
    pub files_skipped_unchanged: usize,
    pub files_skipped_short: usize,
    pub facts_created: usize,
    pub facts_superseded: usize,
    pub procedures_queued: usize,
    pub errors: Vec<String>,
}

#[derive(Debug, Deserialize)]
pub struct ExtractionPayload {
    #[serde(default)]
    pub facts: Vec<ExtractedFact>,
    #[serde(default)]
    pub procedures: Vec<ExtractedProcedure>,
}

#[derive(Debug, Deserialize)]
pub struct ExtractedFact {
    pub title: String,
    pub body: String,
    #[serde(default)]
    pub memory_type: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub supersedes_slug: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct ExtractedProcedure {
    pub title: String,
    pub body: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub supersedes_slug: Option<String>,
    #[serde(default)]
    pub rationale: String,
}

const CONSOLIDATION_SYSTEM_PROMPT: &str = r#"You extract durable engineering and operations memories from coding/ops chat transcripts.
Return ONLY valid JSON matching this schema (no markdown commentary):
{
  "facts": [
    {
      "title": "Short specific title",
      "body": "Concise self-contained fact, decision, schema detail, or user correction",
      "memory_type": "semantic",
      "tags": ["tag1"],
      "supersedes_slug": null
    }
  ],
  "procedures": [
    {
      "title": "Short procedural rule title",
      "body": "Step-by-step workflow, triage checklist, or operational rule learned from this session",
      "tags": ["workflow"],
      "supersedes_slug": null,
      "rationale": "Why this procedure matters or what correction triggered it"
    }
  ]
}
Rules:
- Put factual knowledge, codebase gotchas, architecture decisions, and user corrections in "facts".
- Put repeatable workflows, triage steps, fraud/dispute playbooks, and "always do X before Y" rules in "procedures".
- If a fact or procedure corrects/replaces one of the Existing Memories provided below, set "supersedes_slug" to that existing memory's exact slug.
- Omit ephemeral chatter, one-off typos, and anything already accurately captured in Existing Memories.
- If nothing durable was learned, return {"facts": [], "procedures": []}."#;

pub async fn replay_transcripts(
    state: &AppState,
    opts: &ReplayOptions,
) -> Result<ReplayReport, ConsolidateError> {
    let mut files = if opts.path.is_file() {
        vec![opts.path.clone()]
    } else {
        discover_transcripts(opts.harness, &opts.path)
    };

    if let Some(filter) = &opts.path_filter {
        let needle = filter.to_ascii_lowercase();
        files.retain(|p| p.to_string_lossy().to_ascii_lowercase().contains(&needle));
    }

    let mut report = ReplayReport::default();
    let scope = normalize_scope(&opts.scope);

    for path in files {
        if let Some(max_files) = opts.limit
            && report.files_processed >= max_files
        {
            break;
        }
        report.files_scanned += 1;
        match process_single_transcript(state, &path, opts, &scope).await {
            Ok(FileOutcome::SkippedUnchanged) => report.files_skipped_unchanged += 1,
            Ok(FileOutcome::SkippedShort) => report.files_skipped_short += 1,
            Ok(FileOutcome::Processed {
                facts_created,
                facts_superseded,
                procedures_queued,
            }) => {
                report.files_processed += 1;
                report.facts_created += facts_created;
                report.facts_superseded += facts_superseded;
                report.procedures_queued += procedures_queued;
            }
            Err(err) => {
                report.errors.push(format!("{}: {err}", path.display()));
            }
        }
    }

    Ok(report)
}

enum FileOutcome {
    SkippedUnchanged,
    SkippedShort,
    Processed {
        facts_created: usize,
        facts_superseded: usize,
        procedures_queued: usize,
    },
}

async fn process_single_transcript(
    state: &AppState,
    path: &Path,
    opts: &ReplayOptions,
    scope: &str,
) -> Result<FileOutcome, ConsolidateError> {
    let path_key = path.to_string_lossy().to_string();
    let existing_wm = state.engine.get_watermark(&path_key)?;
    let start_line = existing_wm.as_ref().map(|w| w.last_line).unwrap_or(0);

    let parsed = parse_transcript(opts.harness, path, start_line)?;
    if let Some(wm) = &existing_wm
        && wm.last_mtime_secs == parsed.mtime_secs
        && wm.last_line >= parsed.total_lines
    {
        return Ok(FileOutcome::SkippedUnchanged);
    }

    if parsed.turns.len() < opts.min_turns.max(1) {
        if !opts.dry_run {
            state.engine.upsert_watermark(&IngestionWatermark {
                source_path: path_key,
                harness: opts.harness.as_str().into(),
                last_line: parsed.total_lines,
                last_mtime_secs: parsed.mtime_secs,
                scope: scope.to_string(),
                updated_at: Utc::now().to_rfc3339(),
            })?;
        }
        return Ok(FileOutcome::SkippedShort);
    }

    let rendered = render_transcript_for_llm(&parsed.turns, 24_000);
    if rendered.trim().is_empty() {
        return Ok(FileOutcome::SkippedShort);
    }

    if opts.dry_run {
        return Ok(FileOutcome::Processed {
            facts_created: 0,
            facts_superseded: 0,
            procedures_queued: 0,
        });
    }

    let existing_context =
        build_existing_memories_context(state, &rendered, opts.visibility, scope);
    let user_prompt = format!(
        "Target scope: {scope}\nHarness: {}\nSource file: {}\n{}\n\nTranscript:\n{rendered}",
        opts.harness.as_str(),
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("transcript"),
        existing_context,
    );

    let raw_reply = state
        .llm
        .complete(CONSOLIDATION_SYSTEM_PROMPT, &user_prompt)
        .await?;
    let payload = parse_extraction_json(&raw_reply)?;

    let source_tag = format!("transcript:{}:{}", opts.harness.as_str(), path_key);
    let mut facts_created = 0usize;
    let mut facts_superseded = 0usize;
    let mut procedures_queued = 0usize;

    for fact in payload.facts {
        if fact.title.trim().is_empty() || fact.body.trim().is_empty() {
            continue;
        }
        let mtype = fact
            .memory_type
            .as_deref()
            .and_then(MemoryType::from_str_loose)
            .filter(|t| *t != MemoryType::Procedural)
            .unwrap_or(MemoryType::Semantic);

        let embed_vec = embed_text(state, &fact.title, &fact.body).await;
        let model_name = state.embedder.model_name();
        let embed_ref = embed_vec.as_deref().map(|v| (model_name, v));

        let input = RememberInput {
            title: fact.title,
            body: fact.body,
            memory_type: mtype,
            visibility: opts.visibility,
            source: source_tag.clone(),
            scope: Some(scope.to_string()),
            tags: fact.tags,
            links: vec![],
            slug: None,
        };

        if let Some(target_slug) = fact
            .supersedes_slug
            .as_deref()
            .filter(|s| !s.trim().is_empty())
        {
            match state.engine.supersede_in_scopes(
                target_slug,
                opts.visibility,
                &[scope],
                scope,
                input.clone(),
                embed_ref,
            ) {
                Ok(_) => {
                    facts_superseded += 1;
                    continue;
                }
                Err(MemoryError::NotFound(_)) => {}
                Err(e) => return Err(e.into()),
            }
        }

        state
            .engine
            .remember_in_scope(opts.visibility, scope, input, embed_ref)?;
        facts_created += 1;
    }

    for proc_item in payload.procedures {
        if proc_item.title.trim().is_empty() || proc_item.body.trim().is_empty() {
            continue;
        }
        state.engine.queue_procedure(QueueProcedureInput {
            title: proc_item.title,
            body: proc_item.body,
            scope: scope.to_string(),
            visibility: opts.visibility,
            source: source_tag.clone(),
            tags: proc_item.tags,
            supersedes_slug: proc_item.supersedes_slug.filter(|s| !s.trim().is_empty()),
            rationale: proc_item.rationale,
        })?;
        procedures_queued += 1;
    }

    state.engine.upsert_watermark(&IngestionWatermark {
        source_path: path_key,
        harness: opts.harness.as_str().into(),
        last_line: parsed.total_lines,
        last_mtime_secs: parsed.mtime_secs,
        scope: scope.to_string(),
        updated_at: Utc::now().to_rfc3339(),
    })?;

    Ok(FileOutcome::Processed {
        facts_created,
        facts_superseded,
        procedures_queued,
    })
}

fn build_existing_memories_context(
    state: &AppState,
    transcript_excerpt: &str,
    visibility: Visibility,
    scope: &str,
) -> String {
    let query_seed: String = transcript_excerpt.chars().take(400).collect();
    let Ok(res) = state
        .engine
        .recall_in_scopes(&query_seed, visibility, &[scope], 8, false, None)
    else {
        return String::new();
    };
    if res.hits.is_empty() {
        return String::new();
    }
    let mut lines = vec!["Existing Memories in scope (use exact slug if superseding):".to_string()];
    for hit in res.hits {
        lines.push(format!(
            "- slug=`{}` | title=\"{}\" | snippet: {}",
            hit.slug, hit.title, hit.snippet
        ));
    }
    lines.join("\n")
}

async fn embed_text(state: &AppState, title: &str, body: &str) -> Option<Vec<f32>> {
    if !state.embedder.is_enabled() {
        return None;
    }
    let excerpt: String = body.chars().take(1800).collect();
    let text = format!("{title}\n\n{excerpt}");
    state.embedder.embed(&text).await.ok().flatten()
}

pub fn parse_extraction_json(raw: &str) -> Result<ExtractionPayload, ConsolidateError> {
    let trimmed = raw.trim();
    let candidate = strip_code_fences(trimmed);
    if let Ok(parsed) = serde_json::from_str::<ExtractionPayload>(candidate) {
        return Ok(parsed);
    }
    if let (Some(start), Some(end)) = (candidate.find('{'), candidate.rfind('}'))
        && start < end
        && let Ok(parsed) = serde_json::from_str::<ExtractionPayload>(&candidate[start..=end])
    {
        return Ok(parsed);
    }
    Err(ConsolidateError::Json(format!(
        "failed to parse consolidator JSON output: {}",
        candidate.chars().take(200).collect::<String>()
    )))
}

fn strip_code_fences(s: &str) -> &str {
    let s = s.trim();
    if let Some(rest) = s.strip_prefix("```json") {
        rest.trim().strip_suffix("```").unwrap_or(rest).trim()
    } else if let Some(rest) = s.strip_prefix("```") {
        rest.trim().strip_suffix("```").unwrap_or(rest).trim()
    } else {
        s
    }
}
