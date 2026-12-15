use clap::{Parser, Subcommand};
use melange_memory::{MemoryEngine, Visibility};
use memory_server::config::{Config, expand_tilde};
use memory_server::consolidate::{ReplayOptions, audit_contradictions, replay_transcripts};
use memory_server::eval::{injected, load_cases, run_cases, score_gate};
use memory_server::hook::{HookGate, build_query, candidates, is_follow_up, last_assistant_text};
use memory_server::http::build_router;
use memory_server::llm::LlmBackend;
use memory_server::mcp::{AppState, index_sources, serve_stdio};
use memory_server::sync::{render_launchd_plist, run_sync_once, run_watch_loop};
use memory_server::transcripts::Harness;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use tracing_subscriber::EnvFilter;

#[derive(Parser)]
#[command(
    name = "memory-server",
    version,
    about = "Scoped local MCP memory server"
)]
struct Cli {
    #[arg(short, long, default_value = "memory.toml")]
    config: PathBuf,

    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    Serve,
    McpStdio {
        #[arg(short, long, default_value = "default")]
        policy: String,
    },
    Index {
        #[arg(short, long)]
        source: Option<String>,
    },
    Recall {
        query: String,
        #[arg(short, long, default_value = "default")]
        policy: String,
        #[arg(short, long, default_value_t = 8)]
        limit: usize,
        #[arg(short, long)]
        body: bool,
    },
    Replay {
        #[arg(long)]
        harness: String,
        #[arg(long)]
        path: String,
        #[arg(long, default_value = "global")]
        scope: String,
        #[arg(long, value_delimiter = ',')]
        allowed_scopes: Vec<String>,
        #[arg(long, default_value = "work_safe")]
        visibility: String,
        #[arg(long)]
        filter: Option<String>,
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long, default_value_t = 2)]
        min_turns: usize,
        #[arg(long)]
        include_subagents: bool,
        #[arg(long, default_value_t = 3)]
        concurrency: usize,
        #[arg(long)]
        extract_procedures: bool,
        #[arg(long)]
        dry_run: bool,
    },
    Review {
        #[command(subcommand)]
        action: ReviewAction,
    },
    Sync {
        #[arg(long)]
        max_per_source: Option<usize>,
        #[arg(long)]
        skip_transcripts: bool,
    },
    Watch {
        #[arg(long, default_value_t = 1800)]
        interval_secs: u64,
        #[arg(long)]
        max_per_source: Option<usize>,
        #[arg(long)]
        skip_transcripts: bool,
    },
    LaunchdPlist {
        #[arg(long, default_value = "com.tanishqjasoria.memory-sync")]
        label: String,
        #[arg(long, default_value_t = 1800)]
        interval_secs: u64,
        #[arg(long, default_value_t = 5)]
        max_per_source: usize,
        #[arg(long, default_value = "~/.local/share/memory/sync.log")]
        log_path: String,
        #[arg(short, long)]
        output: Option<String>,
    },
    Dedup {
        #[arg(long, default_value_t = 0.90)]
        threshold: f64,
        #[arg(long)]
        dry_run: bool,
    },
    AuditContradictions {
        #[arg(long, default_value_t = 0.72)]
        min_sim: f64,
        #[arg(long, default_value_t = 0.90)]
        max_sim: f64,
        #[arg(long, default_value_t = 60)]
        limit: usize,
        #[arg(long)]
        dry_run: bool,
    },
    HookRecall {
        #[arg(long, default_value = "default")]
        policy: String,
        #[arg(long, default_value_t = 3)]
        limit: usize,
        #[arg(long, default_value_t = 45.0)]
        min_score: f64,
        #[arg(long, default_value_t = 0.0)]
        min_sim: f64,
    },
    Eval {
        #[arg(long)]
        cases: PathBuf,
        #[arg(short, long, default_value = "default")]
        policy: String,
        #[arg(short, long, default_value_t = 3)]
        limit: usize,
        #[arg(long)]
        no_context: bool,
        #[arg(long, default_value_t = 0.0)]
        min_score: f64,
        #[arg(long, default_value_t = 0.0)]
        min_sim: f64,
        #[arg(long)]
        sweep: bool,
        #[arg(long)]
        show: bool,
    },
    Stats,
}

#[derive(Subcommand)]
enum ReviewAction {
    List {
        #[arg(long, default_value = "default")]
        policy: String,
        #[arg(long, default_value = "pending")]
        status: String,
        #[arg(long, default_value_t = 50)]
        limit: usize,
    },
    Approve {
        id: String,
        #[arg(long, default_value = "default")]
        policy: String,
    },
    Keep {
        id: String,
        #[arg(long, default_value = "default")]
        policy: String,
    },
    Reject {
        id: String,
        #[arg(long, default_value = "default")]
        policy: String,
    },
    Clear {
        #[arg(long, default_value = "default")]
        policy: String,
    },
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    let is_stdio = matches!(cli.command, Command::McpStdio { .. });
    if !is_stdio {
        tracing_subscriber::fmt()
            .with_env_filter(
                EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
            )
            .init();
    }

    let config = Arc::new(Config::load(&cli.config)?);
    let engine = Arc::new(MemoryEngine::open(&config.db_path(), config.vault_dir())?);
    let embedder = config.build_embedding_backend()?;
    let llm = LlmBackend::from_config(&config.llm)?;
    let auth_token = config.resolve_auth_token()?;

    let state = AppState {
        engine,
        embedder,
        llm,
        config: Arc::clone(&config),
        auth_token,
    };

    match cli.command {
        Command::Serve => {
            if state.config.server.index_on_startup && !state.config.sources.is_empty() {
                let report = index_sources(&state, None).await?;
                tracing::info!(
                    sources = report.sources.len(),
                    embedded = report.embedded,
                    "startup index complete"
                );
            }
            let addr: SocketAddr =
                format!("{}:{}", state.config.server.host, state.config.server.port).parse()?;
            let app = build_router(state);
            let listener = tokio::net::TcpListener::bind(addr).await?;
            tracing::info!("memory-server listening on http://{addr}");
            axum::serve(listener, app)
                .with_graceful_shutdown(shutdown_signal())
                .await?;
        }
        Command::McpStdio { policy } => {
            let resolved = state.config.resolve_policy(&policy)?;
            serve_stdio(state, resolved).await?;
        }
        Command::Index { source } => {
            let report = index_sources(&state, source.as_deref()).await?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Command::Recall {
            query,
            policy,
            limit,
            body,
        } => {
            let resolved = state.config.resolve_policy(&policy)?;
            let scope_refs: Vec<&str> = resolved.read_scopes.iter().map(String::as_str).collect();
            let qvec = if state.embedder.is_enabled() {
                state.embedder.embed(&query).await.ok().flatten()
            } else {
                None
            };
            let model_name = state.embedder.model_name();
            let res = state.engine.recall_in_scopes(
                &query,
                resolved.visibility,
                &scope_refs,
                limit,
                body,
                qvec.as_deref().map(|v| (model_name, v)),
            )?;
            println!("{}", serde_json::to_string_pretty(&res)?);
        }
        Command::Replay {
            harness,
            path,
            scope,
            allowed_scopes,
            visibility,
            filter,
            limit,
            min_turns,
            include_subagents,
            concurrency,
            extract_procedures,
            dry_run,
        } => {
            let parsed_harness = Harness::from_str_loose(&harness).ok_or_else(|| {
                format!("unknown harness '{harness}' (expected claude, antigravity, or pi)")
            })?;
            let vis = Visibility::from_str_loose(&visibility)
                .ok_or_else(|| format!("invalid visibility '{visibility}'"))?;
            let opts = ReplayOptions {
                harness: parsed_harness,
                path: expand_tilde(&path),
                scope,
                allowed_scopes,
                visibility: vis,
                path_filter: filter,
                limit,
                min_turns,
                include_subagents,
                concurrency,
                extract_procedures,
                dry_run,
            };
            let report = replay_transcripts(&state, &opts).await?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Command::Review { action } => match action {
            ReviewAction::List {
                policy,
                status,
                limit,
            } => {
                let resolved = state.config.resolve_policy(&policy)?;
                let scope_refs: Vec<&str> =
                    resolved.read_scopes.iter().map(String::as_str).collect();
                let items = state.engine.list_pending_procedures(
                    resolved.visibility,
                    &scope_refs,
                    Some(&status),
                    limit,
                )?;
                println!("{}", serde_json::to_string_pretty(&items)?);
            }
            ReviewAction::Approve { id, policy } => {
                let resolved = state.config.resolve_policy(&policy)?;
                let scope_refs: Vec<&str> =
                    resolved.read_scopes.iter().map(String::as_str).collect();
                let (proc_item, rec) =
                    state
                        .engine
                        .approve_procedure(&id, resolved.visibility, &scope_refs, None)?;
                if state.embedder.is_enabled() {
                    let excerpt: String = rec.body.chars().take(1800).collect();
                    let text = format!("{}\n\n{}", rec.title, excerpt);
                    if let Ok(Some(vec)) = state.embedder.embed(&text).await {
                        let _ = state.engine.upsert_embedding(
                            &rec.id,
                            state.embedder.model_name(),
                            &vec,
                        );
                    }
                }
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "procedure": proc_item,
                        "memory": rec,
                    }))?
                );
            }
            ReviewAction::Keep { id, policy } => {
                let resolved = state.config.resolve_policy(&policy)?;
                let scope_refs: Vec<&str> =
                    resolved.read_scopes.iter().map(String::as_str).collect();
                let (proc_item, rec) =
                    state
                        .engine
                        .keep_procedure(&id, resolved.visibility, &scope_refs, None)?;
                if state.embedder.is_enabled() {
                    let excerpt: String = rec.body.chars().take(1800).collect();
                    let text = format!("{}\n\n{}", rec.title, excerpt);
                    if let Ok(Some(vec)) = state.embedder.embed(&text).await {
                        let _ = state.engine.upsert_embedding(
                            &rec.id,
                            state.embedder.model_name(),
                            &vec,
                        );
                    }
                }
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "procedure": proc_item,
                        "memory": rec,
                    }))?
                );
            }
            ReviewAction::Reject { id, policy } => {
                let resolved = state.config.resolve_policy(&policy)?;
                let scope_refs: Vec<&str> =
                    resolved.read_scopes.iter().map(String::as_str).collect();
                let proc_item = state.engine.reject_procedure(&id, &scope_refs)?;
                println!("{}", serde_json::to_string_pretty(&proc_item)?);
            }
            ReviewAction::Clear { policy } => {
                let resolved = state.config.resolve_policy(&policy)?;
                let scope_refs: Vec<&str> =
                    resolved.read_scopes.iter().map(String::as_str).collect();
                let rejected = state.engine.reject_all_pending_procedures(&scope_refs)?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "rejected_pending": rejected,
                    }))?
                );
            }
        },
        Command::Sync {
            max_per_source,
            skip_transcripts,
        } => {
            let report = run_sync_once(&state, max_per_source, skip_transcripts).await?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Command::Watch {
            interval_secs,
            max_per_source,
            skip_transcripts,
        } => {
            run_watch_loop(&state, interval_secs, max_per_source, skip_transcripts).await;
        }
        Command::LaunchdPlist {
            label,
            interval_secs,
            max_per_source,
            log_path,
            output,
        } => {
            let bin = std::env::current_exe()?;
            let cfg_abs = std::fs::canonicalize(&cli.config).unwrap_or_else(|_| cli.config.clone());
            let log = expand_tilde(&log_path);
            let plist = render_launchd_plist(
                &label,
                &bin,
                &cfg_abs,
                &log,
                interval_secs,
                Some(max_per_source),
            );
            if let Some(out_path) = output {
                let target = expand_tilde(&out_path);
                if let Some(parent) = target.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::write(&target, &plist)?;
                println!("wrote {}", target.display());
            } else {
                print!("{plist}");
            }
        }
        Command::Dedup { threshold, dry_run } => {
            let model_name = state.embedder.model_name();
            let report = state
                .engine
                .dedup_memories(model_name, threshold, dry_run)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Command::AuditContradictions {
            min_sim,
            max_sim,
            limit,
            dry_run,
        } => {
            let report = audit_contradictions(&state, min_sim, max_sim, limit, dry_run).await?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Command::HookRecall {
            policy,
            limit,
            min_score,
            min_sim,
        } => {
            run_hook_recall(&state, &policy, limit, HookGate { min_score, min_sim }).await?;
        }
        Command::Eval {
            cases,
            policy,
            limit,
            no_context,
            min_score,
            min_sim,
            sweep,
            show,
        } => {
            let loaded = load_cases(&expand_tilde(&cases.to_string_lossy()))?;
            let runs = run_cases(&state, &policy, loaded, limit, !no_context).await?;
            if sweep {
                for s in [0.0, 45.0, 80.0, 100.0, 120.0, 140.0, 160.0, 200.0] {
                    for m in [0.0, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85] {
                        let report = score_gate(
                            &runs,
                            HookGate {
                                min_score: s,
                                min_sim: m,
                            },
                        );
                        println!("{}", serde_json::to_string(&report)?);
                    }
                }
            } else {
                let gate = HookGate { min_score, min_sim };
                println!(
                    "{}",
                    serde_json::to_string_pretty(&score_gate(&runs, gate))?
                );
                if show {
                    for h in injected(&runs, gate) {
                        println!("{}", serde_json::to_string(&h)?);
                    }
                }
            }
        }
        Command::Stats => {
            let stats = state.engine.stats()?;
            println!("{}", serde_json::to_string_pretty(&stats)?);
        }
    }

    Ok(())
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
}

async fn run_hook_recall(
    state: &AppState,
    policy_name: &str,
    limit: usize,
    gate: HookGate,
) -> Result<(), Box<dyn std::error::Error>> {
    use std::io::Read;
    let mut raw = String::new();
    std::io::stdin().read_to_string(&mut raw)?;
    let parsed: serde_json::Value = match serde_json::from_str(&raw) {
        Ok(v) => v,
        Err(_) => return Ok(()),
    };
    let Some(prompt) = parsed.get("prompt").and_then(serde_json::Value::as_str) else {
        return Ok(());
    };
    let trimmed = prompt.trim();
    if trimmed.len() < 6 || trimmed.starts_with('/') {
        return Ok(());
    }
    let context = if is_follow_up(trimmed) {
        parsed
            .get("transcript_path")
            .and_then(serde_json::Value::as_str)
            .and_then(|p| last_assistant_text(std::path::Path::new(p)))
    } else {
        None
    };
    let query = build_query(trimmed, context.as_deref());
    let Ok(hits) = candidates(state, policy_name, &query, limit).await else {
        return Ok(());
    };
    let strong: Vec<_> = hits.into_iter().filter(|h| gate.admits(h)).collect();
    if strong.is_empty() {
        return Ok(());
    }

    let mut lines = vec!["Relevant local memories (from memory-server):".to_string()];
    for h in strong {
        lines.push(format!(
            "- [{} | {}] {}: {}",
            h.scope, h.slug, h.title, h.snippet
        ));
    }
    let out = serde_json::json!({
        "hookSpecificOutput": {
            "hookEventName": "UserPromptSubmit",
            "additionalContext": lines.join("\n")
        }
    });
    println!("{out}");
    Ok(())
}
