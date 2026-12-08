use clap::{Parser, Subcommand};
use melange_memory::MemoryEngine;
use memory_server::config::Config;
use memory_server::http::build_router;
use memory_server::llm::LlmBackend;
use memory_server::mcp::{AppState, index_sources, serve_stdio};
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
    Stats,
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
