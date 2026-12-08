use axum::body::Body;
use axum::http::{Request, StatusCode};
use melange_memory::{EmbeddingBackend, MemoryEngine};
use memory_server::config::{Config, LlmConfig};
use memory_server::http::build_router;
use memory_server::llm::{LlmBackend, LlmError};
use memory_server::mcp::AppState;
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
