use crate::config::{Config, ResolvedPolicy, expand_tilde};
use crate::llm::LlmBackend;
use melange_memory::{
    EmbeddingBackend, MemoryEngine, MemoryError, MemoryType, RememberInput, Visibility,
    normalize_scope,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

pub const PROTOCOL_VERSION: &str = "2025-03-26";

#[derive(Clone)]
pub struct AppState {
    pub engine: Arc<MemoryEngine>,
    pub embedder: EmbeddingBackend,
    pub llm: LlmBackend,
    pub config: Arc<Config>,
    pub auth_token: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SourceSyncEntry {
    pub name: String,
    pub scope: String,
    pub indexed: usize,
    pub pruned: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct SyncReport {
    pub sources: Vec<SourceSyncEntry>,
    pub embedded: usize,
}

pub async fn index_sources(
    state: &AppState,
    only_name: Option<&str>,
) -> Result<SyncReport, MemoryError> {
    let mut entries = Vec::new();
    let mut matched = false;
    for src in &state.config.sources {
        if let Some(target) = only_name
            && src.name != target
        {
            continue;
        }
        matched = true;
        let vis = Visibility::from_str_loose(&src.visibility).unwrap_or(Visibility::WorkSafe);
        let root = expand_tilde(&src.path);
        let report = state
            .engine
            .index_markdown_dir(&src.name, &root, &src.scope, vis)?;
        entries.push(SourceSyncEntry {
            name: src.name.clone(),
            scope: normalize_scope(&src.scope),
            indexed: report.indexed,
            pruned: report.pruned,
        });
    }
    if let Some(target) = only_name
        && !matched
    {
        return Err(MemoryError::NotFound(format!("source '{target}'")));
    }
    let embedded = if state.embedder.is_enabled() {
        state
            .engine
            .backfill_embeddings(&state.embedder, 64)
            .await?
    } else {
        0
    };
    Ok(SyncReport {
        sources: entries,
        embedded,
    })
}

#[derive(Debug, Deserialize)]
pub struct JsonRpcRequest {
    pub jsonrpc: Option<String>,
    pub id: Option<Value>,
    pub method: String,
    #[serde(default)]
    pub params: Value,
}

pub async fn handle_mcp_request(
    state: &AppState,
    policy: &ResolvedPolicy,
    req: JsonRpcRequest,
) -> Option<Value> {
    let id = req.id?;
    let resp = match req.method.as_str() {
        "initialize" => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {
                    "tools": {}
                },
                "serverInfo": {
                    "name": "memory-server",
                    "version": env!("CARGO_PKG_VERSION")
                }
            }
        }),
        "ping" => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {}
        }),
        "tools/list" => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "tools": tool_definitions()
            }
        }),
        "tools/call" => handle_tool_call(state, policy, id, &req.params).await,
        other => jsonrpc_error(id, -32601, &format!("method not found: {other}")),
    };
    Some(resp)
}

async fn handle_tool_call(
    state: &AppState,
    policy: &ResolvedPolicy,
    id: Value,
    params: &Value,
) -> Value {
    let Some(name) = params.get("name").and_then(Value::as_str) else {
        return jsonrpc_error(id, -32602, "missing tool name");
    };
    let args = params
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));

    let outcome = match name {
        "memory_recall" => tool_recall(state, policy, &args).await,
        "memory_remember" => tool_remember(state, policy, &args).await,
        "memory_supersede" => tool_supersede(state, policy, &args).await,
        "memory_index" => tool_index(state, policy, &args).await,
        "memory_stats" => tool_stats(state),
        "memory_review_list" => tool_review_list(state, policy, &args),
        "memory_review_decide" => tool_review_decide(state, policy, &args).await,
        other => return jsonrpc_error(id, -32602, &format!("unknown tool: {other}")),
    };

    match outcome {
        Ok(payload) => {
            let text = serde_json::to_string_pretty(&payload).unwrap_or_else(|_| "{}".into());
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "content": [{ "type": "text", "text": text }],
                    "isError": false
                }
            })
        }
        Err(msg) => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "content": [{ "type": "text", "text": msg }],
                "isError": true
            }
        }),
    }
}

async fn tool_recall(
    state: &AppState,
    policy: &ResolvedPolicy,
    args: &Value,
) -> Result<Value, String> {
    let query = args
        .get("query")
        .and_then(Value::as_str)
        .ok_or_else(|| "missing required parameter 'query'".to_string())?;
    let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(8) as usize;
    let include_body = args
        .get("include_body")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let include_global = args
        .get("include_global")
        .and_then(Value::as_bool)
        .unwrap_or(true);

    let effective_scopes =
        resolve_effective_read_scopes(policy, args.get("scopes"), include_global)?;
    let scope_refs: Vec<&str> = effective_scopes.iter().map(String::as_str).collect();

    let query_vec = if state.embedder.is_enabled() {
        match state.embedder.embed(query).await {
            Ok(v) => v,
            Err(err) => {
                tracing::warn!("query embedding failed, falling back to BM25: {err}");
                None
            }
        }
    } else {
        None
    };

    let model_name = state.embedder.model_name();
    let q_embed = query_vec.as_deref().map(|v| (model_name, v));

    let res = state
        .engine
        .recall_in_scopes(
            query,
            policy.visibility,
            &scope_refs,
            limit,
            include_body,
            q_embed,
        )
        .map_err(|e| e.to_string())?;
    if include_body {
        serde_json::to_value(res).map_err(|e| e.to_string())
    } else {
        let compact_hits: Vec<Value> = res
            .hits
            .into_iter()
            .map(|h| {
                json!({
                    "slug": h.slug,
                    "title": h.title,
                    "scope": h.scope,
                    "source": h.source,
                    "score": h.score,
                    "via_hop": h.via_hop,
                    "sim": h.sim,
                    "id_match": h.id_match,
                    "snippet": h.snippet,
                })
            })
            .collect();
        Ok(json!({
            "query": res.query,
            "filtered_out_count": res.filtered_out_count,
            "used_embeddings": res.used_embeddings,
            "hits": compact_hits,
        }))
    }
}

async fn tool_remember(
    state: &AppState,
    policy: &ResolvedPolicy,
    args: &Value,
) -> Result<Value, String> {
    let title = args
        .get("title")
        .and_then(Value::as_str)
        .ok_or_else(|| "missing required parameter 'title'".to_string())?
        .to_string();
    let body = args
        .get("body")
        .and_then(Value::as_str)
        .ok_or_else(|| "missing required parameter 'body'".to_string())?
        .to_string();
    let memory_type = args
        .get("memory_type")
        .and_then(Value::as_str)
        .and_then(MemoryType::from_str_loose)
        .unwrap_or(MemoryType::Semantic);
    let requested_vis = args
        .get("visibility")
        .and_then(Value::as_str)
        .and_then(Visibility::from_str_loose)
        .unwrap_or(policy.visibility);
    let tags = extract_string_vec(args.get("tags"));
    let links = extract_string_vec(args.get("links"));
    let slug = args.get("slug").and_then(Value::as_str).map(String::from);

    let embed_vec = maybe_embed(&state.embedder, &title, &body).await;
    let model_name = state.embedder.model_name();
    let embed_ref = embed_vec.as_deref().map(|v| (model_name, v));

    let input = RememberInput {
        title,
        body,
        memory_type,
        visibility: requested_vis,
        source: format!("mcp:{}", policy.name),
        scope: Some(policy.write_scope.clone()),
        tags,
        links,
        slug,
        valid_from: None,
    };

    let rec = state
        .engine
        .remember_in_scope(policy.visibility, &policy.write_scope, input, embed_ref)
        .map_err(|e| e.to_string())?;
    serde_json::to_value(rec).map_err(|e| e.to_string())
}

async fn tool_supersede(
    state: &AppState,
    policy: &ResolvedPolicy,
    args: &Value,
) -> Result<Value, String> {
    let target = args
        .get("target")
        .and_then(Value::as_str)
        .ok_or_else(|| "missing required parameter 'target'".to_string())?;
    let title = args
        .get("title")
        .and_then(Value::as_str)
        .ok_or_else(|| "missing required parameter 'title'".to_string())?
        .to_string();
    let body = args
        .get("body")
        .and_then(Value::as_str)
        .ok_or_else(|| "missing required parameter 'body'".to_string())?
        .to_string();
    let memory_type = args
        .get("memory_type")
        .and_then(Value::as_str)
        .and_then(MemoryType::from_str_loose)
        .unwrap_or(MemoryType::Semantic);
    let requested_vis = args
        .get("visibility")
        .and_then(Value::as_str)
        .and_then(Visibility::from_str_loose)
        .unwrap_or(policy.visibility);
    let tags = extract_string_vec(args.get("tags"));
    let links = extract_string_vec(args.get("links"));
    let slug = args.get("slug").and_then(Value::as_str).map(String::from);

    let embed_vec = maybe_embed(&state.embedder, &title, &body).await;
    let model_name = state.embedder.model_name();
    let embed_ref = embed_vec.as_deref().map(|v| (model_name, v));

    let scope_refs: Vec<&str> = policy.read_scopes.iter().map(String::as_str).collect();
    let input = RememberInput {
        title,
        body,
        memory_type,
        visibility: requested_vis,
        source: format!("mcp:{}", policy.name),
        scope: Some(policy.write_scope.clone()),
        tags,
        links,
        slug,
        valid_from: None,
    };

    let (old_id, rec) = state
        .engine
        .supersede_in_scopes(
            target,
            policy.visibility,
            &scope_refs,
            &policy.write_scope,
            input,
            embed_ref,
        )
        .map_err(|e| e.to_string())?;
    Ok(json!({
        "superseded_id": old_id,
        "replacement": rec,
    }))
}

async fn tool_index(
    state: &AppState,
    policy: &ResolvedPolicy,
    args: &Value,
) -> Result<Value, String> {
    if !policy.allow_admin {
        return Err(format!(
            "policy '{}' is not permitted to run memory_index",
            policy.name
        ));
    }
    let only = args.get("source").and_then(Value::as_str);
    let report = index_sources(state, only)
        .await
        .map_err(|e| e.to_string())?;
    serde_json::to_value(report).map_err(|e| e.to_string())
}

fn tool_stats(state: &AppState) -> Result<Value, String> {
    let stats = state.engine.stats().map_err(|e| e.to_string())?;
    serde_json::to_value(stats).map_err(|e| e.to_string())
}

fn tool_review_list(
    state: &AppState,
    policy: &ResolvedPolicy,
    args: &Value,
) -> Result<Value, String> {
    let status = args
        .get("status")
        .and_then(Value::as_str)
        .or(Some("pending"));
    let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(50) as usize;
    let effective_scopes = resolve_effective_read_scopes(policy, args.get("scopes"), false)?;
    let scope_refs: Vec<&str> = effective_scopes.iter().map(String::as_str).collect();
    let items = state
        .engine
        .list_pending_procedures(policy.visibility, &scope_refs, status, limit)
        .map_err(|e| e.to_string())?;
    serde_json::to_value(items).map_err(|e| e.to_string())
}

async fn tool_review_decide(
    state: &AppState,
    policy: &ResolvedPolicy,
    args: &Value,
) -> Result<Value, String> {
    let id = args
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| "missing required parameter 'id'".to_string())?;
    let decision = args
        .get("decision")
        .and_then(Value::as_str)
        .ok_or_else(|| "missing required parameter 'decision'".to_string())?;
    let scope_refs: Vec<&str> = policy.read_scopes.iter().map(String::as_str).collect();

    match decision.trim().to_ascii_lowercase().as_str() {
        "approve" => {
            let (proc_item, mut rec) = state
                .engine
                .approve_procedure(id, policy.visibility, &scope_refs, None)
                .map_err(|e| e.to_string())?;
            if let Some(vec) = maybe_embed(&state.embedder, &rec.title, &rec.body).await {
                let _ = state
                    .engine
                    .upsert_embedding(&rec.id, state.embedder.model_name(), &vec);
                rec.reinforced_at = rec.reinforced_at.clone();
            }
            Ok(json!({ "procedure": proc_item, "memory": rec }))
        }
        "keep" => {
            let (proc_item, rec) = state
                .engine
                .keep_procedure(id, policy.visibility, &scope_refs, None)
                .map_err(|e| e.to_string())?;
            if let Some(vec) = maybe_embed(&state.embedder, &rec.title, &rec.body).await {
                let _ = state
                    .engine
                    .upsert_embedding(&rec.id, state.embedder.model_name(), &vec);
            }
            Ok(json!({ "procedure": proc_item, "memory": rec }))
        }
        "reject" => {
            let proc_item = state
                .engine
                .reject_procedure(id, &scope_refs)
                .map_err(|e| e.to_string())?;
            Ok(json!({ "procedure": proc_item }))
        }
        other => Err(format!(
            "invalid decision '{other}'; expected 'approve', 'keep' or 'reject'"
        )),
    }
}

fn resolve_effective_read_scopes(
    policy: &ResolvedPolicy,
    requested: Option<&Value>,
    include_global: bool,
) -> Result<Vec<String>, String> {
    let Some(val) = requested else {
        return Ok(policy.read_scopes.clone());
    };
    let arr = val
        .as_array()
        .ok_or_else(|| "'scopes' must be an array of strings".to_string())?;
    if arr.is_empty() {
        return Ok(policy.read_scopes.clone());
    }
    let mut out = Vec::new();
    for item in arr {
        let Some(raw) = item.as_str() else {
            return Err("'scopes' entries must be strings".to_string());
        };
        let norm = normalize_scope(raw);
        if !policy.read_scopes.is_empty() && !policy.read_scopes.contains(&norm) {
            return Err(format!(
                "scope '{norm}' is not allowed by policy '{}'",
                policy.name
            ));
        }
        if !out.contains(&norm) {
            out.push(norm);
        }
    }
    if include_global {
        let global = melange_memory::DEFAULT_SCOPE.to_string();
        let global_allowed = policy.read_scopes.is_empty() || policy.read_scopes.contains(&global);
        if global_allowed && !out.contains(&global) {
            out.push(global);
        }
    }
    Ok(out)
}

async fn maybe_embed(embedder: &EmbeddingBackend, title: &str, body: &str) -> Option<Vec<f32>> {
    if !embedder.is_enabled() {
        return None;
    }
    let excerpt: String = body.chars().take(1800).collect();
    let text = format!("{title}\n\n{excerpt}");
    match embedder.embed(&text).await {
        Ok(v) => v,
        Err(err) => {
            tracing::warn!("write embedding failed: {err}");
            None
        }
    }
}

fn extract_string_vec(val: Option<&Value>) -> Vec<String> {
    val.and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(String::from)
                .collect()
        })
        .unwrap_or_default()
}

fn jsonrpc_error(id: Value, code: i64, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message
        }
    })
}

fn tool_definitions() -> Value {
    json!([
        {
            "name": "memory_recall",
            "description": "Hybrid BM25 + semantic + 2-hop wikilink memory recall clamped to the active policy's visibility and allowed scopes.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string" },
                    "scopes": { "type": "array", "items": { "type": "string" } },
                    "include_global": { "type": "boolean" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 25 },
                    "include_body": { "type": "boolean" }
                },
                "required": ["query"]
            }
        },
        {
            "name": "memory_remember",
            "description": "Store a new memory in the active policy's write scope.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "title": { "type": "string" },
                    "body": { "type": "string" },
                    "memory_type": { "type": "string" },
                    "visibility": { "type": "string" },
                    "tags": { "type": "array", "items": { "type": "string" } },
                    "links": { "type": "array", "items": { "type": "string" } },
                    "slug": { "type": "string" }
                },
                "required": ["title", "body"]
            }
        },
        {
            "name": "memory_supersede",
            "description": "Bi-temporal update: supersede an existing active memory by id or slug with a replacement.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "target": { "type": "string" },
                    "title": { "type": "string" },
                    "body": { "type": "string" },
                    "memory_type": { "type": "string" },
                    "visibility": { "type": "string" },
                    "tags": { "type": "array", "items": { "type": "string" } },
                    "links": { "type": "array", "items": { "type": "string" } },
                    "slug": { "type": "string" }
                },
                "required": ["target", "title", "body"]
            }
        },
        {
            "name": "memory_index",
            "description": "Re-index configured Markdown sources and backfill embeddings.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "source": { "type": "string" }
                }
            }
        },
        {
            "name": "memory_stats",
            "description": "Return active, superseded, edge, and embedding counts broken down by scope, type, and visibility.",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        },
        {
            "name": "memory_review_list",
            "description": "List queued procedural rules awaiting review (or already decided), clamped to the active policy's allowed scopes.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "status": { "type": "string", "enum": ["pending", "approved", "kept", "rejected"] },
                    "scopes": { "type": "array", "items": { "type": "string" } },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 200 }
                }
            }
        },
        {
            "name": "memory_review_decide",
            "description": "Decide a queued item by id. 'approve' stores it and supersedes the memory it matched, 'keep' stores it alongside that memory, 'reject' discards it.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "id": { "type": "string" },
                    "decision": { "type": "string", "enum": ["approve", "keep", "reject"] }
                },
                "required": ["id", "decision"]
            }
        }
    ])
}

pub async fn serve_stdio(state: AppState, policy: ResolvedPolicy) -> Result<(), std::io::Error> {
    let stdin = BufReader::new(tokio::io::stdin());
    let mut lines = stdin.lines();
    let mut stdout = tokio::io::stdout();

    while let Some(line) = lines.next_line().await? {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: JsonRpcRequest = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(err) => {
                let err_resp = jsonrpc_error(Value::Null, -32700, &format!("parse error: {err}"));
                let out = serde_json::to_string(&err_resp).unwrap_or_default();
                stdout.write_all(out.as_bytes()).await?;
                stdout.write_all(b"\n").await?;
                stdout.flush().await?;
                continue;
            }
        };
        if let Some(resp) = handle_mcp_request(&state, &policy, req).await {
            let out = serde_json::to_string(&resp).unwrap_or_default();
            stdout.write_all(out.as_bytes()).await?;
            stdout.write_all(b"\n").await?;
            stdout.flush().await?;
        }
    }
    Ok(())
}
