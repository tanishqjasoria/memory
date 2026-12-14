use crate::llm::LlmError;
use crate::mcp::AppState;
use crate::transcripts::{
    Harness, discover_transcripts, parse_transcript, render_transcript_chunks,
};
use chrono::Utc;
use melange_memory::{
    IngestionWatermark, MemoryError, MemoryType, QueueProcedureInput, RememberInput, Visibility,
    normalize_scope,
};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use thiserror::Error;
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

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
    pub path: PathBuf,
    pub scope: String,
    pub allowed_scopes: Vec<String>,
    pub visibility: Visibility,
    pub path_filter: Option<String>,
    pub limit: Option<usize>,
    pub min_turns: usize,
    pub include_subagents: bool,
    pub concurrency: usize,
    pub extract_procedures: bool,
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
    pub scope: Option<String>,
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
    pub scope: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub supersedes_slug: Option<String>,
    #[serde(default)]
    pub rationale: String,
}

const CONSOLIDATION_SYSTEM_PROMPT: &str = r#"You extract only high-signal, genuinely novel durable memories from coding/ops chat transcripts.
Return ONLY valid JSON matching this schema (no markdown commentary):
{
  "facts": [
    {
      "title": "Short specific title",
      "body": "Concise self-contained fact, decision, schema detail, or explicit user correction",
      "memory_type": "semantic",
      "scope": "fraud-ops",
      "tags": ["tag1"],
      "supersedes_slug": null
    }
  ],
  "procedures": [
    {
      "title": "Short procedural rule title",
      "body": "Step-by-step workflow or standing rule explicitly stated or corrected by the user",
      "scope": "fraud-ops",
      "tags": ["workflow"],
      "supersedes_slug": null,
      "rationale": "What explicit user correction triggered this rule"
    }
  ]
}
Rules:
- Extract AT MOST 3 facts per chunk. Return {"facts": [], "procedures": []} if nothing genuinely new and durable was learned.
- NEVER extract facts that merely restate, paraphrase, or tangentially reference something already covered in Existing Memories.
- Only include a procedure if the user explicitly stated a standing rule or corrected an agent workflow; otherwise return "procedures": [].
- Choose "scope" strictly from the Allowed Scopes list provided in the user prompt (use "fraud-ops" for fraud, disputes, Sardine, Rain card risk, abuse, chargebacks, or fraud-ops workflows).
- If a fact corrects or replaces one of the Existing Memories provided below, set "supersedes_slug" to that existing memory's exact slug."#;

pub async fn replay_transcripts(
    state: &AppState,
    opts: &ReplayOptions,
) -> Result<ReplayReport, ConsolidateError> {
    let mut files = if opts.path.is_file() {
        vec![opts.path.clone()]
    } else {
        discover_transcripts(opts.harness, &opts.path, opts.include_subagents)
    };

    if let Some(filter) = &opts.path_filter {
        let needle = filter.to_ascii_lowercase();
        files.retain(|p| p.to_string_lossy().to_ascii_lowercase().contains(&needle));
    }

    let default_scope = normalize_scope(&opts.scope);
    let allowed_scopes = build_allowed_scopes(&default_scope, &opts.allowed_scopes);
    let mut report = ReplayReport::default();

    let mut work_items: Vec<PathBuf> = Vec::new();
    for path in files {
        if let Some(max_files) = opts.limit
            && work_items.len() >= max_files
        {
            break;
        }
        report.files_scanned += 1;
        match precheck_transcript(state, &path, opts, &default_scope)? {
            Precheck::SkippedUnchanged => report.files_skipped_unchanged += 1,
            Precheck::SkippedShort => report.files_skipped_short += 1,
            Precheck::Ready => {
                if opts.dry_run {
                    report.files_processed += 1;
                } else {
                    work_items.push(path);
                }
            }
        }
    }

    if opts.dry_run || work_items.is_empty() {
        return Ok(report);
    }

    let concurrency = opts.concurrency.clamp(1, 16);
    let sem = Arc::new(Semaphore::new(concurrency));
    let mut join_set = JoinSet::new();

    for path in work_items {
        let permit = Arc::clone(&sem)
            .acquire_owned()
            .await
            .expect("semaphore closed");
        let st = state.clone();
        let o = opts.clone();
        let def_scope = default_scope.clone();
        let allowed = allowed_scopes.clone();
        join_set.spawn(async move {
            let _permit = permit;
            let res = consolidate_ready_transcript(&st, &path, &o, &def_scope, &allowed).await;
            (path, res)
        });
    }

    while let Some(joined) = join_set.join_next().await {
        match joined {
            Ok((_path, Ok(outcome))) => {
                report.files_processed += 1;
                report.facts_created += outcome.facts_created;
                report.facts_superseded += outcome.facts_superseded;
                report.procedures_queued += outcome.procedures_queued;
                if report.files_processed.is_multiple_of(10) {
                    tracing::info!(
                        processed = report.files_processed,
                        facts = report.facts_created + report.facts_superseded,
                        procedures = report.procedures_queued,
                        errors = report.errors.len(),
                        "replay progress"
                    );
                }
            }
            Ok((path, Err(err))) => {
                report.errors.push(format!("{}: {err}", path.display()));
            }
            Err(join_err) => {
                report.errors.push(format!("worker join error: {join_err}"));
            }
        }
    }

    Ok(report)
}

enum Precheck {
    SkippedUnchanged,
    SkippedShort,
    Ready,
}

struct ConsolidatedOutcome {
    facts_created: usize,
    facts_superseded: usize,
    procedures_queued: usize,
}

fn precheck_transcript(
    state: &AppState,
    path: &Path,
    opts: &ReplayOptions,
    default_scope: &str,
) -> Result<Precheck, ConsolidateError> {
    let path_key = path.to_string_lossy().to_string();
    let existing_wm = state.engine.get_watermark(&path_key)?;
    let start_line = existing_wm.as_ref().map(|w| w.last_line).unwrap_or(0);
    let parsed = parse_transcript(opts.harness, path, start_line)?;

    if let Some(wm) = &existing_wm
        && wm.last_mtime_secs == parsed.mtime_secs
        && wm.last_line >= parsed.total_lines
    {
        return Ok(Precheck::SkippedUnchanged);
    }

    if parsed.turns.len() < opts.min_turns.max(1) {
        if !opts.dry_run {
            state.engine.upsert_watermark(&IngestionWatermark {
                source_path: path_key,
                harness: opts.harness.as_str().into(),
                last_line: parsed.total_lines,
                last_mtime_secs: parsed.mtime_secs,
                scope: default_scope.to_string(),
                updated_at: Utc::now().to_rfc3339(),
            })?;
        }
        return Ok(Precheck::SkippedShort);
    }

    let chunks = render_transcript_chunks(&parsed.turns, 20_000);
    if chunks.is_empty() {
        return Ok(Precheck::SkippedShort);
    }

    Ok(Precheck::Ready)
}

async fn consolidate_ready_transcript(
    state: &AppState,
    path: &Path,
    opts: &ReplayOptions,
    default_scope: &str,
    allowed_scopes: &[String],
) -> Result<ConsolidatedOutcome, ConsolidateError> {
    let path_key = path.to_string_lossy().to_string();
    let existing_wm = state.engine.get_watermark(&path_key)?;
    let start_line = existing_wm.as_ref().map(|w| w.last_line).unwrap_or(0);
    let parsed = parse_transcript(opts.harness, path, start_line)?;
    let chunks = render_transcript_chunks(&parsed.turns, 20_000);

    let scope_refs: Vec<&str> = allowed_scopes.iter().map(String::as_str).collect();
    let cwd_line = parsed
        .cwd
        .as_deref()
        .map(|c| format!("Working directory: {c}\n"))
        .unwrap_or_default();
    let source_tag = format!("transcript:{}:{}", opts.harness.as_str(), path_key);

    let mut facts_created = 0usize;
    let mut facts_superseded = 0usize;
    let mut procedures_queued = 0usize;

    for chunk in chunks {
        let existing_context =
            build_existing_memories_context(state, &chunk.text, opts.visibility, &scope_refs).await;

        let user_prompt = format!(
            "Default scope: {default_scope}\nAllowed Scopes: {}\nHarness: {}\n{cwd_line}Source file: {}\n{}\n\nTranscript:\n{}",
            allowed_scopes.join(", "),
            opts.harness.as_str(),
            path.file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("transcript"),
            existing_context,
            chunk.text,
        );

        let raw_reply = state
            .llm
            .complete(CONSOLIDATION_SYSTEM_PROMPT, &user_prompt)
            .await?;
        let payload = parse_extraction_json(&raw_reply)?;

        for fact in payload.facts {
            if fact.title.trim().is_empty() || fact.body.trim().is_empty() {
                continue;
            }
            let item_scope =
                resolve_item_scope(fact.scope.as_deref(), default_scope, allowed_scopes);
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
                title: fact.title.clone(),
                body: fact.body.clone(),
                memory_type: mtype,
                visibility: opts.visibility,
                source: source_tag.clone(),
                scope: Some(item_scope.clone()),
                tags: fact.tags.clone(),
                links: vec![],
                slug: None,
                valid_from: chunk.latest_timestamp.clone(),
            };

            if let Some(target_slug) = fact
                .supersedes_slug
                .as_deref()
                .filter(|s| !s.trim().is_empty())
            {
                match state.engine.supersede_in_scopes(
                    target_slug,
                    opts.visibility,
                    &scope_refs,
                    &item_scope,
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

            if let Some(vec) = embed_vec.as_deref()
                && let Ok(Some((existing_id, existing_slug, sim))) = state
                    .engine
                    .find_nearest_active(&item_scope, model_name, vec, 0.85)
            {
                if sim >= 0.96 {
                    let _ = state.engine.reinforce_node(&existing_id);
                    continue;
                }
                state.engine.queue_procedure(QueueProcedureInput {
                    title: fact.title,
                    body: fact.body,
                    scope: item_scope,
                    visibility: opts.visibility,
                    source: source_tag.clone(),
                    tags: fact.tags,
                    supersedes_slug: Some(existing_slug),
                    rationale: format!(
                        "Near match (sim={sim:.2}) to existing memory; queued to avoid silently dropping a correction"
                    ),
                })?;
                procedures_queued += 1;
                continue;
            }

            state
                .engine
                .remember_in_scope(opts.visibility, &item_scope, input, embed_ref)?;
            facts_created += 1;
        }

        if opts.extract_procedures {
            for proc_item in payload.procedures {
                if proc_item.title.trim().is_empty() || proc_item.body.trim().is_empty() {
                    continue;
                }
                let item_scope =
                    resolve_item_scope(proc_item.scope.as_deref(), default_scope, allowed_scopes);
                state.engine.queue_procedure(QueueProcedureInput {
                    title: proc_item.title,
                    body: proc_item.body,
                    scope: item_scope,
                    visibility: opts.visibility,
                    source: source_tag.clone(),
                    tags: proc_item.tags,
                    supersedes_slug: proc_item.supersedes_slug.filter(|s| !s.trim().is_empty()),
                    rationale: proc_item.rationale,
                })?;
                procedures_queued += 1;
            }
        }

        state.engine.upsert_watermark(&IngestionWatermark {
            source_path: path_key.clone(),
            harness: opts.harness.as_str().into(),
            last_line: chunk.last_line + 1,
            last_mtime_secs: parsed.mtime_secs,
            scope: default_scope.to_string(),
            updated_at: Utc::now().to_rfc3339(),
        })?;
    }

    state.engine.upsert_watermark(&IngestionWatermark {
        source_path: path_key,
        harness: opts.harness.as_str().into(),
        last_line: parsed.total_lines,
        last_mtime_secs: parsed.mtime_secs,
        scope: default_scope.to_string(),
        updated_at: Utc::now().to_rfc3339(),
    })?;

    Ok(ConsolidatedOutcome {
        facts_created,
        facts_superseded,
        procedures_queued,
    })
}

fn build_allowed_scopes(default_scope: &str, requested: &[String]) -> Vec<String> {
    let mut out = vec![normalize_scope(default_scope)];
    for s in requested {
        let norm = normalize_scope(s);
        if !out.contains(&norm) {
            out.push(norm);
        }
    }
    out
}

fn resolve_item_scope(
    suggested: Option<&str>,
    default_scope: &str,
    allowed_scopes: &[String],
) -> String {
    if let Some(raw) = suggested {
        let norm = normalize_scope(raw);
        if allowed_scopes.contains(&norm) {
            return norm;
        }
    }
    default_scope.to_string()
}

async fn build_existing_memories_context(
    state: &AppState,
    transcript_excerpt: &str,
    visibility: Visibility,
    scopes: &[&str],
) -> String {
    let query_seed: String = transcript_excerpt.chars().take(1200).collect();
    let qvec = if state.embedder.is_enabled() {
        state.embedder.embed(&query_seed).await.ok().flatten()
    } else {
        None
    };
    let model_name = state.embedder.model_name();
    let Ok(res) = state.engine.recall_in_scopes(
        &query_seed,
        visibility,
        scopes,
        10,
        false,
        qvec.as_deref().map(|v| (model_name, v)),
    ) else {
        return String::new();
    };
    if res.hits.is_empty() {
        return String::new();
    }
    let mut lines = vec!["Existing Memories in scope (use exact slug if superseding):".to_string()];
    for hit in res.hits {
        lines.push(format!(
            "- slug=`{}` | scope=`{}` | title=\"{}\" | snippet: {}",
            hit.slug, hit.scope, hit.title, hit.snippet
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

#[derive(Debug, Clone, Default, Serialize)]
pub struct ContradictionAuditReport {
    pub candidates_checked: usize,
    pub retired_count: usize,
    pub retired_titles: Vec<String>,
    pub errors: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct ContradictionBatchResponse {
    #[serde(default)]
    retire_ids: Vec<String>,
}

const CONTRADICTION_SYSTEM_PROMPT: &str = r#"You audit pairs of (CURATED_MEMORY, TRANSCRIPT_MEMORY) to retire outdated or contradicted transcript memories.
Return ONLY valid JSON: {"retire_ids": ["transcript_id_1", ...]}
Rules:
- Include a transcript_id in "retire_ids" ONLY if the transcript memory directly contradicts the curated memory, is obsolete/superseded by it (e.g. recommends a dead credential/route/path, or claims something is "unproven" that the curated memory marks as resolved/verified), or is strictly redundant with the curated memory.
- Do NOT retire a transcript memory if it adds distinct, still-valid details that complement the curated memory.
- If none should be retired, return {"retire_ids": []}."#;

pub async fn audit_contradictions(
    state: &AppState,
    min_sim: f64,
    max_sim: f64,
    limit: usize,
    dry_run: bool,
) -> Result<ContradictionAuditReport, ConsolidateError> {
    let model = state.embedder.model_name();
    let candidates = state
        .engine
        .find_contradiction_candidates(model, min_sim, max_sim, limit)?;
    let mut report = ContradictionAuditReport {
        candidates_checked: candidates.len(),
        ..ContradictionAuditReport::default()
    };
    if candidates.is_empty() || dry_run {
        return Ok(report);
    }

    let mut any_retired = false;
    for chunk in candidates.chunks(10) {
        let mut prompt_lines = Vec::new();
        for pair in chunk {
            prompt_lines.push(format!(
                "PAIR (sim={}):\n  CURATED [{}]: {}\n  {}\n  TRANSCRIPT_ID: {}\n  TRANSCRIPT: {}\n  {}\n",
                pair.similarity,
                pair.curated_slug,
                pair.curated_title,
                pair.curated_body,
                pair.transcript_id,
                pair.transcript_title,
                pair.transcript_body,
            ));
        }
        let user_prompt = prompt_lines.join("\n---\n");
        let raw = match state
            .llm
            .complete(CONTRADICTION_SYSTEM_PROMPT, &user_prompt)
            .await
        {
            Ok(r) => r,
            Err(err) => {
                report.errors.push(err.to_string());
                continue;
            }
        };
        let cleaned = strip_code_fences(&raw);
        let parsed: Option<ContradictionBatchResponse> =
            serde_json::from_str(cleaned).ok().or_else(|| {
                let start = cleaned.find('{')?;
                let end = cleaned.rfind('}')?;
                (start < end)
                    .then(|| serde_json::from_str(&cleaned[start..=end]).ok())
                    .flatten()
            });
        let Some(resp) = parsed else {
            report
                .errors
                .push("failed to parse contradiction batch JSON".into());
            continue;
        };
        for pair in chunk {
            if resp.retire_ids.contains(&pair.transcript_id)
                && state
                    .engine
                    .mark_superseded(&pair.transcript_id, &pair.curated_id)?
            {
                report.retired_count += 1;
                report.retired_titles.push(pair.transcript_title.clone());
                any_retired = true;
            }
        }
    }

    if any_retired {
        state.engine.rebuild_edges()?;
    }
    Ok(report)
}
