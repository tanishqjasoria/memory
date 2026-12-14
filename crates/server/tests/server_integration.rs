use axum::body::Body;
use axum::http::{Request, StatusCode};
use melange_memory::{EmbeddingBackend, MemoryEngine};
use melange_memory::{MemoryType, RememberInput, Visibility};
use memory_server::config::{Config, LlmConfig};
use memory_server::consolidate::{ReplayOptions, parse_extraction_json, replay_transcripts};
use memory_server::http::build_router;
use memory_server::llm::{LlmBackend, LlmError};
use memory_server::mcp::AppState;
use memory_server::sync::{render_launchd_plist, run_sync_once};
use memory_server::transcripts::{Harness, parse_transcript};
use serde_json::{Value, json};
use std::sync::Arc;
use tempfile::tempdir;
use tower::ServiceExt;

fn test_state(
    auth_token: Option<&str>,
    fraud_dir: &std::path::Path,
    personal_dir: &std::path::Path,
) -> AppState {
    let toml_str = format!(
        r#"
[server]
host = "127.0.0.1"
port = 6789
db_path = ":memory:"

[embeddings]
backend = "none"

[llm]
backend = "none"

[[sources]]
name = "fraud-docs"
path = "{fraud}"
scope = "fraud-ops"
visibility = "work_safe"

[[sources]]
name = "personal-docs"
path = "{personal}"
scope = "personal"
visibility = "private_only"

[policies.default]
visibility = "private_only"
read_scopes = []
write_scope = "global"

[policies.fraud-ops]
visibility = "work_safe"
read_scopes = ["global", "fraud-ops"]
write_scope = "fraud-ops"
"#,
        fraud = fraud_dir.display(),
        personal = personal_dir.display(),
    );

    let cfg: Config = toml::from_str(&toml_str).unwrap();
    cfg.validate().unwrap();
    let engine = Arc::new(MemoryEngine::open_in_memory(None).unwrap());
    AppState {
        engine,
        embedder: EmbeddingBackend::None,
        llm: LlmBackend::None,
        config: Arc::new(cfg),
        auth_token: auth_token.map(String::from),
    }
}

async fn post_mcp(
    app: &axum::Router,
    token: Option<&str>,
    policy: Option<&str>,
    payload: Value,
) -> (StatusCode, Value) {
    let mut builder = Request::builder()
        .method("POST")
        .uri("/mcp")
        .header("content-type", "application/json");
    if let Some(t) = token {
        builder = builder.header("authorization", format!("Bearer {t}"));
    }
    if let Some(p) = policy {
        builder = builder.header("x-memory-policy", p);
    }
    let req = builder
        .body(Body::from(serde_json::to_vec(&payload).unwrap()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let json = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, json)
}

#[tokio::test]
async fn http_health_auth_and_policy_guards() {
    let dir = tempdir().unwrap();
    let state = test_state(Some("secret-token"), dir.path(), dir.path());
    let app = build_router(state);

    let health = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(health.status(), StatusCode::OK);

    let init = json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}});
    let (status, _) = post_mcp(&app, None, None, init.clone()).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    let (status, _) = post_mcp(&app, Some("wrong"), None, init.clone()).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    let (status, _) = post_mcp(&app, Some("secret-token"), Some("unknown"), init.clone()).await;
    assert_eq!(status, StatusCode::FORBIDDEN);

    let (status, body) = post_mcp(&app, Some("secret-token"), Some("fraud-ops"), init).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["result"]["serverInfo"]["name"], "memory-server");
}

#[tokio::test]
async fn mcp_index_recall_remember_supersede_and_scope_isolation() {
    let dir = tempdir().unwrap();
    let fraud_dir = dir.path().join("fraud");
    let personal_dir = dir.path().join("personal");
    std::fs::create_dir_all(&fraud_dir).unwrap();
    std::fs::create_dir_all(&personal_dir).unwrap();

    std::fs::write(
        fraud_dir.join("sardine.md"),
        "---\ntitle: Sardine Velocity\n---\n\nAlways check shadow hit rate before enforcing.",
    )
    .unwrap();
    std::fs::write(
        personal_dir.join("journal.md"),
        "---\ntitle: Personal Journal\n---\n\nPersonal reflection on shadow work.",
    )
    .unwrap();

    let state = test_state(None, &fraud_dir, &personal_dir);
    let app = build_router(state);

    let (status, idx_resp) = post_mcp(
        &app,
        None,
        Some("default"),
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": { "name": "memory_index", "arguments": {} }
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(idx_resp["result"]["isError"], false);

    let (_, fraud_recall) = post_mcp(
        &app,
        None,
        Some("fraud-ops"),
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "memory_recall",
                "arguments": { "query": "shadow", "include_body": true }
            }
        }),
    )
    .await;
    let payload: Value = serde_json::from_str(
        fraud_recall["result"]["content"][0]["text"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    let hits = payload["hits"].as_array().unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0]["scope"], "fraud-ops");
    assert_eq!(payload["filtered_out_count"], 1);

    let (_, widen_err) = post_mcp(
        &app,
        None,
        Some("fraud-ops"),
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "memory_recall",
                "arguments": { "query": "shadow", "scopes": ["personal"] }
            }
        }),
    )
    .await;
    assert_eq!(widen_err["result"]["isError"], true);

    let (_, rem_resp) = post_mcp(
        &app,
        None,
        Some("fraud-ops"),
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "memory_remember",
                "arguments": {
                    "title": "Rain Hold Rule",
                    "body": "Use 14-day hold for force-capture merchants.",
                    "memory_type": "procedural",
                    "slug": "fraud/rain-hold-v1"
                }
            }
        }),
    )
    .await;
    assert_eq!(rem_resp["result"]["isError"], false);

    let (_, cross_sup) = post_mcp(
        &app,
        None,
        Some("fraud-ops"),
        json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "memory_supersede",
                "arguments": {
                    "target": "personal-docs/journal",
                    "title": "Hijack",
                    "body": "Attempted cross-scope overwrite"
                }
            }
        }),
    )
    .await;
    assert_eq!(cross_sup["result"]["isError"], true);

    let (_, ok_sup) = post_mcp(
        &app,
        None,
        Some("fraud-ops"),
        json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "memory_supersede",
                "arguments": {
                    "target": "fraud/rain-hold-v1",
                    "title": "Rain Hold Rule",
                    "body": "Use 21-day hold for force-capture merchants.",
                    "memory_type": "procedural"
                }
            }
        }),
    )
    .await;
    assert_eq!(ok_sup["result"]["isError"], false);

    let (_, stats_resp) = post_mcp(
        &app,
        None,
        Some("default"),
        json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": { "name": "memory_stats", "arguments": {} }
        }),
    )
    .await;
    let stats: Value =
        serde_json::from_str(stats_resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(stats["total_superseded"], 1);
    assert_eq!(stats["by_scope"]["fraud-ops"], 2);
}

#[tokio::test]
async fn llm_backend_cli_and_disabled_paths() {
    assert!(matches!(
        LlmBackend::None.complete("sys", "hello").await,
        Err(LlmError::Disabled)
    ));

    let cli_cfg = LlmConfig {
        backend: "cli".into(),
        command: "/bin/cat".into(),
        args: vec![],
        timeout_secs: 10,
        api_base: None,
        api_key: None,
        model: None,
    };
    let cli = LlmBackend::from_config(&cli_cfg).unwrap();
    let out = cli.complete("SYSTEM", "USER_PROMPT").await.unwrap();
    assert!(out.contains("SYSTEM"));
    assert!(out.contains("USER_PROMPT"));

    let fail_cfg = LlmConfig {
        backend: "cli".into(),
        command: "/usr/bin/false".into(),
        args: vec![],
        timeout_secs: 10,
        api_base: None,
        api_key: None,
        model: None,
    };
    let fail = LlmBackend::from_config(&fail_cfg).unwrap();
    assert!(matches!(
        fail.complete("", "hi").await,
        Err(LlmError::ProcessFailed { .. })
    ));
}

#[test]
fn config_validation_rejects_bad_inputs() {
    let bad_vis: Config = toml::from_str(
        r#"
[[sources]]
name = "s"
path = "/tmp"
visibility = "bogus"
"#,
    )
    .unwrap();
    assert!(bad_vis.validate().is_err());

    let empty_name: Config = toml::from_str(
        r#"
[[sources]]
name = "   "
path = "/tmp"
"#,
    )
    .unwrap();
    assert!(empty_name.validate().is_err());
}

#[test]
fn transcript_parsers_handle_claude_antigravity_and_pi() {
    let dir = tempdir().unwrap();

    let claude_file = dir.path().join("claude.jsonl");
    std::fs::write(
        &claude_file,
        concat!(
            "{\"type\":\"user\",\"cwd\":\"/repo\",\"timestamp\":\"2026-12-01T00:00:00Z\",\"message\":{\"role\":\"user\",\"content\":\"Why did rule 42 fire?\"}}\n",
            "{\"type\":\"assistant\",\"isSidechain\":true,\"message\":{\"role\":\"assistant\",\"content\":\"sidechain ignored\"}}\n",
            "{\"type\":\"assistant\",\"timestamp\":\"2026-12-01T00:00:05Z\",\"message\":{\"role\":\"assistant\",\"content\":[{\"type\":\"thinking\",\"thinking\":\"...\"},{\"type\":\"text\",\"text\":\"Rule 42 uses 7d velocity.\"}]}}\n"
        ),
    )
    .unwrap();
    let parsed_c = parse_transcript(Harness::Claude, &claude_file, 0).unwrap();
    assert_eq!(parsed_c.cwd.as_deref(), Some("/repo"));
    assert_eq!(parsed_c.turns.len(), 2);
    assert_eq!(parsed_c.turns[1].text, "Rule 42 uses 7d velocity.");

    let agy_file = dir.path().join("transcript.jsonl");
    std::fs::write(
        &agy_file,
        concat!(
            "{\"type\":\"USER_INPUT\",\"content\":\"Check dispute 99\",\"created_at\":\"2026-12-01T00:00:00Z\"}\n",
            "{\"type\":\"PLANNER_RESPONSE\",\"tool_calls\":[{}]}\n",
            "{\"type\":\"PLANNER_RESPONSE\",\"content\":\"Dispute 99 is 10.4 fraud.\",\"created_at\":\"2026-12-01T00:00:02Z\"}\n"
        ),
    )
    .unwrap();
    let parsed_a = parse_transcript(Harness::Antigravity, &agy_file, 0).unwrap();
    assert_eq!(parsed_a.turns.len(), 2);
    assert_eq!(parsed_a.turns[1].role, "assistant");

    let pi_file = dir.path().join("pi.jsonl");
    std::fs::write(
        &pi_file,
        concat!(
            "{\"type\":\"session\",\"cwd\":\"/work/fraud\",\"id\":\"s1\"}\n",
            "{\"type\":\"message\",\"message\":{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"Verify refund hold\"}]}}\n",
            "{\"type\":\"message\",\"message\":{\"role\":\"assistant\",\"content\":\"Use 21d hold.\"}}\n"
        ),
    )
    .unwrap();
    let parsed_p = parse_transcript(Harness::Pi, &pi_file, 0).unwrap();
    assert_eq!(parsed_p.cwd.as_deref(), Some("/work/fraud"));
    assert_eq!(parsed_p.turns.len(), 2);

    let incremental = parse_transcript(Harness::Pi, &pi_file, 2).unwrap();
    assert_eq!(incremental.turns.len(), 1);
    assert_eq!(incremental.turns[0].text, "Use 21d hold.");
}

#[tokio::test]
async fn replay_consolidator_auto_supersedes_facts_and_queues_procedures() {
    let dir = tempdir().unwrap();
    let transcript_file = dir.path().join("session.jsonl");
    std::fs::write(
        &transcript_file,
        concat!(
            "{\"type\":\"USER_INPUT\",\"content\":\"Actually Rain force-capture hold is 21 days now, not 14.\"}\n",
            "{\"type\":\"PLANNER_RESPONSE\",\"content\":\"Got it, I will check Rain webhook logs before filing Linear tickets.\"}\n"
        ),
    )
    .unwrap();

    let mock_llm_json = r#"```json
{
  "facts": [
    {
      "title": "Rain Force-Capture Hold",
      "body": "Rain force-capture hold period is 21 days.",
      "memory_type": "semantic",
      "tags": ["rain", "fraud"],
      "supersedes_slug": "fraud/rain-hold-old"
    }
  ],
  "procedures": [
    {
      "title": "Rain Webhook Check Before Ticket",
      "body": "Always verify Rain webhook delivery logs before filing a missing-webhook Linear ticket.",
      "tags": ["fraud-ops", "rain"],
      "supersedes_slug": null,
      "rationale": "User corrected escalation sequence"
    }
  ]
}
```"#;

    let mut state = test_state(None, dir.path(), dir.path());
    state.llm = LlmBackend::from_config(&LlmConfig {
        backend: "cli".into(),
        command: "/bin/sh".into(),
        args: vec![
            "-c".into(),
            format!("cat >/dev/null; printf '%s' '{}'", mock_llm_json),
        ],
        timeout_secs: 10,
        api_base: None,
        api_key: None,
        model: None,
    })
    .unwrap();

    state
        .engine
        .remember_in_scope(
            Visibility::WorkSafe,
            "fraud-ops",
            RememberInput {
                title: "Rain Force-Capture Hold".into(),
                body: "Rain force-capture hold period is 14 days.".into(),
                memory_type: MemoryType::Semantic,
                visibility: Visibility::WorkSafe,
                source: "seed".into(),
                scope: Some("fraud-ops".into()),
                tags: vec!["rain".into()],
                links: vec![],
                slug: Some("fraud/rain-hold-old".into()),
                valid_from: None,
            },
            None,
        )
        .unwrap();

    let opts = ReplayOptions {
        harness: Harness::Antigravity,
        path: transcript_file.clone(),
        scope: "fraud-ops".into(),
        allowed_scopes: vec!["fraud-ops".into(), "appledore".into()],
        visibility: Visibility::WorkSafe,
        path_filter: None,
        limit: None,
        min_turns: 2,
        include_subagents: false,
        concurrency: 2,
        extract_procedures: true,
        dry_run: false,
    };

    let rep1 = replay_transcripts(&state, &opts).await.unwrap();
    assert_eq!(rep1.files_processed, 1);
    assert_eq!(rep1.facts_superseded, 1);
    assert_eq!(rep1.facts_created, 0);
    assert_eq!(rep1.procedures_queued, 1);

    let rep2 = replay_transcripts(&state, &opts).await.unwrap();
    assert_eq!(rep2.files_skipped_unchanged, 1);
    assert_eq!(rep2.files_processed, 0);

    let recall = state
        .engine
        .recall_in_scopes(
            "force-capture hold",
            Visibility::WorkSafe,
            &["fraud-ops"],
            5,
            true,
            None,
        )
        .unwrap();
    assert_eq!(recall.hits.len(), 1);
    assert!(recall.hits[0].body.as_deref().unwrap().contains("21 days"));

    let app = build_router(state);
    let (_, list_resp) = post_mcp(
        &app,
        None,
        Some("fraud-ops"),
        json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": { "name": "memory_review_list", "arguments": {} }
        }),
    )
    .await;
    let queued: Value =
        serde_json::from_str(list_resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    let proc_id = queued[0]["id"].as_str().unwrap().to_string();

    let (_, approve_resp) = post_mcp(
        &app,
        None,
        Some("fraud-ops"),
        json!({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "memory_review_decide",
                "arguments": { "id": proc_id, "decision": "approve" }
            }
        }),
    )
    .await;
    assert_eq!(approve_resp["result"]["isError"], false);

    assert!(parse_extraction_json("not json at all").is_err());
}

#[tokio::test]
async fn sync_once_and_launchd_plist_generation() {
    let dir = tempdir().unwrap();
    let docs_dir = dir.path().join("docs");
    let tx_dir = dir.path().join("tx");
    std::fs::create_dir_all(&docs_dir).unwrap();
    std::fs::create_dir_all(&tx_dir).unwrap();
    std::fs::write(docs_dir.join("note.md"), "Sync test markdown document.").unwrap();
    std::fs::write(
        tx_dir.join("transcript.jsonl"),
        "{\"type\":\"USER_INPUT\",\"content\":\"Remember X\"}\n{\"type\":\"PLANNER_RESPONSE\",\"content\":\"Noted X\"}\n",
    )
    .unwrap();

    let toml_str = format!(
        r#"
[[sources]]
name = "docs"
path = "{docs}"
scope = "global"
visibility = "work_safe"

[[transcript_sources]]
name = "agy"
harness = "antigravity"
path = "{tx}"
scope = "fraud-ops"
visibility = "work_safe"
max_per_run = 2
"#,
        docs = docs_dir.display(),
        tx = tx_dir.display(),
    );
    let cfg: Config = toml::from_str(&toml_str).unwrap();
    cfg.validate().unwrap();
    let engine = Arc::new(MemoryEngine::open_in_memory(None).unwrap());
    let state = AppState {
        engine,
        embedder: EmbeddingBackend::None,
        llm: LlmBackend::None,
        config: Arc::new(cfg),
        auth_token: None,
    };

    let rep = run_sync_once(&state, None, false).await.unwrap();
    assert_eq!(rep.markdown.sources[0].indexed, 1);
    assert!(rep.transcripts.is_empty());

    let plist = render_launchd_plist(
        "com.example.memory-sync",
        std::path::Path::new("/usr/local/bin/memory-server"),
        std::path::Path::new("/etc/memory.toml"),
        std::path::Path::new("/tmp/sync.log"),
        1800,
        Some(5),
    );
    assert!(plist.contains("com.example.memory-sync"));
    assert!(plist.contains("<integer>1800</integer>"));
    assert!(plist.contains("--max-per-source"));
}

#[tokio::test]
async fn mcp_compact_recall_reports_identifier_matches_and_explains_empty_queries() {
    let dir = tempdir().unwrap();
    let fraud_dir = dir.path().join("fraud");
    let personal_dir = dir.path().join("personal");
    std::fs::create_dir_all(&fraud_dir).unwrap();
    std::fs::create_dir_all(&personal_dir).unwrap();
    std::fs::write(
        fraud_dir.join("harness.md"),
        "---\ntitle: Harness ticket\n---\n\nThe regression harness is tracked under TXN-10360.",
    )
    .unwrap();

    let app = build_router(test_state(None, &fraud_dir, &personal_dir));
    let call = |id: u64, name: &str, arguments: Value| {
        json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": { "name": name, "arguments": arguments }
        })
    };

    let (_, idx) = post_mcp(
        &app,
        None,
        Some("default"),
        call(1, "memory_index", json!({})),
    )
    .await;
    assert_eq!(idx["result"]["isError"], false);

    let (_, recall) = post_mcp(
        &app,
        None,
        Some("fraud-ops"),
        call(
            2,
            "memory_recall",
            json!({ "query": "status of TXN-10360" }),
        ),
    )
    .await;
    let payload: Value =
        serde_json::from_str(recall["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    let hit = &payload["hits"][0];
    assert_eq!(hit["title"], "Harness ticket");
    assert_eq!(hit["id_match"], true);
    assert!(hit.get("sim").is_some(), "{hit}");

    let (_, empty) = post_mcp(
        &app,
        None,
        Some("fraud-ops"),
        call(3, "memory_recall", json!({ "query": "lets do it" })),
    )
    .await;
    assert_eq!(empty["result"]["isError"], true);
    let message = empty["result"]["content"][0]["text"].as_str().unwrap();
    assert!(message.contains("no searchable terms"), "{message}");
}
