use crate::config::expand_tilde;
use crate::consolidate::{ReplayOptions, ReplayReport, replay_transcripts};
use crate::mcp::{AppState, SyncReport, index_sources};
use crate::transcripts::Harness;
use melange_memory::{MemoryError, Visibility};
use serde::Serialize;
use std::path::Path;
use std::time::Duration;

#[derive(Debug, Clone, Serialize)]
pub struct TranscriptSyncEntry {
    pub name: String,
    pub scope: String,
    pub report: ReplayReport,
}

#[derive(Debug, Clone, Serialize)]
pub struct FullSyncReport {
    pub markdown: SyncReport,
    pub transcripts: Vec<TranscriptSyncEntry>,
}

pub async fn run_sync_once(
    state: &AppState,
    max_per_source: Option<usize>,
    skip_transcripts: bool,
) -> Result<FullSyncReport, MemoryError> {
    let markdown = index_sources(state, None).await?;
    let mut transcripts = Vec::new();

    if !skip_transcripts && state.llm.is_enabled() {
        for ts in &state.config.transcript_sources {
            let Some(harness) = Harness::from_str_loose(&ts.harness) else {
                continue;
            };
            let vis = Visibility::from_str_loose(&ts.visibility).unwrap_or(Visibility::WorkSafe);
            let limit = max_per_source.or(ts.max_per_run);
            let opts = ReplayOptions {
                harness,
                path: expand_tilde(&ts.path),
                scope: ts.scope.clone(),
                allowed_scopes: ts.allowed_scopes.clone(),
                visibility: vis,
                path_filter: ts.path_filter.clone(),
                limit,
                min_turns: ts.min_turns,
                include_subagents: false,
                concurrency: 2,
                extract_procedures: ts.extract_procedures,
                dry_run: false,
            };
            let report = match replay_transcripts(state, &opts).await {
                Ok(r) => r,
                Err(err) => ReplayReport {
                    errors: vec![err.to_string()],
                    ..ReplayReport::default()
                },
            };
            transcripts.push(TranscriptSyncEntry {
                name: ts.name.clone(),
                scope: ts.scope.clone(),
                report,
            });
        }
    }

    Ok(FullSyncReport {
        markdown,
        transcripts,
    })
}

pub async fn run_watch_loop(
    state: &AppState,
    interval_secs: u64,
    max_per_source: Option<usize>,
    skip_transcripts: bool,
) {
    let interval = Duration::from_secs(interval_secs.max(30));
    loop {
        match run_sync_once(state, max_per_source, skip_transcripts).await {
            Ok(report) => {
                let proc_queued: usize = report
                    .transcripts
                    .iter()
                    .map(|t| t.report.procedures_queued)
                    .sum();
                let facts: usize = report
                    .transcripts
                    .iter()
                    .map(|t| t.report.facts_created + t.report.facts_superseded)
                    .sum();
                tracing::info!(
                    md_sources = report.markdown.sources.len(),
                    embedded = report.markdown.embedded,
                    facts,
                    proc_queued,
                    "sync cycle complete"
                );
            }
            Err(err) => {
                tracing::error!("sync cycle failed: {err}");
            }
        }

        tokio::select! {
            _ = tokio::time::sleep(interval) => {}
            _ = tokio::signal::ctrl_c() => {
                tracing::info!("watch loop received shutdown signal");
                break;
            }
        }
    }
}

pub fn render_launchd_plist(
    label: &str,
    binary_path: &Path,
    config_path: &Path,
    log_path: &Path,
    interval_secs: u64,
    max_per_source: Option<usize>,
) -> String {
    let mut args = vec![
        binary_path.display().to_string(),
        "--config".to_string(),
        config_path.display().to_string(),
        "sync".to_string(),
    ];
    if let Some(max) = max_per_source {
        args.push("--max-per-source".to_string());
        args.push(max.to_string());
    }
    let args_xml = args
        .iter()
        .map(|a| format!("        <string>{}</string>", xml_escape(a)))
        .collect::<Vec<_>>()
        .join("\n");
    let home = std::env::var("HOME").unwrap_or_else(|_| "/Users/eurus".into());
    let path_env = format!("{home}/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin");

    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>{label}</string>
    <key>ProgramArguments</key>
    <array>
{args_xml}
    </array>
    <key>EnvironmentVariables</key>
    <dict>
        <key>PATH</key>
        <string>{path_env}</string>
    </dict>
    <key>StartInterval</key>
    <integer>{interval}</integer>
    <key>RunAtLoad</key>
    <true/>
    <key>StandardOutPath</key>
    <string>{log}</string>
    <key>StandardErrorPath</key>
    <string>{log}</string>
</dict>
</plist>
"#,
        label = xml_escape(label),
        args_xml = args_xml,
        path_env = xml_escape(&path_env),
        interval = interval_secs.max(60),
        log = xml_escape(&log_path.display().to_string()),
    )
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}
