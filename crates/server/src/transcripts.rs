use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Harness {
    Claude,
    Antigravity,
    Pi,
}

impl Harness {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Claude => "claude",
            Self::Antigravity => "antigravity",
            Self::Pi => "pi",
        }
    }

    pub fn from_str_loose(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "claude" | "claude-code" | "claude_code" => Some(Self::Claude),
            "antigravity" | "agy" => Some(Self::Antigravity),
            "pi" => Some(Self::Pi),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptTurn {
    pub role: String,
    pub text: String,
    pub timestamp: Option<String>,
    #[serde(default)]
    pub line_index: usize,
}

#[derive(Debug, Clone)]
pub struct TranscriptChunk {
    pub text: String,
    pub last_line: usize,
    pub latest_timestamp: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ParsedTranscript {
    pub harness: Harness,
    pub path: PathBuf,
    pub cwd: Option<String>,
    pub mtime_secs: i64,
    pub total_lines: usize,
    pub turns: Vec<TranscriptTurn>,
}

pub fn discover_transcripts(
    harness: Harness,
    root: &Path,
    include_subagents: bool,
) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if !root.exists() {
        return out;
    }
    collect_transcripts(harness, root, include_subagents, &mut out);
    out.sort_by_key(|p| {
        let mtime = std::fs::metadata(p)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_secs())
            .unwrap_or(0);
        (mtime, p.clone())
    });
    out
}

fn collect_transcripts(
    harness: Harness,
    dir: &Path,
    include_subagents: bool,
    out: &mut Vec<PathBuf>,
) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if path.is_dir() {
            if !include_subagents
                && (name == "subagents" || name.to_ascii_lowercase().contains("ablation"))
            {
                continue;
            }
            collect_transcripts(harness, &path, include_subagents, out);
            continue;
        }
        let matched = match harness {
            Harness::Claude | Harness::Pi => name.ends_with(".jsonl"),
            Harness::Antigravity => name == "transcript.jsonl",
        };
        if matched {
            out.push(path);
        }
    }
}

pub fn parse_transcript(
    harness: Harness,
    path: &Path,
    start_line: usize,
) -> std::io::Result<ParsedTranscript> {
    let meta = std::fs::metadata(path)?;
    let mtime_secs = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);

    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut cwd: Option<String> = None;
    let mut turns = Vec::new();
    let mut total_lines = 0usize;

    for line_res in reader.lines() {
        let line = match line_res {
            Ok(l) => l,
            Err(_) => {
                total_lines += 1;
                continue;
            }
        };
        let line_idx = total_lines;
        total_lines += 1;

        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(obj) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };

        if cwd.is_none() {
            cwd = extract_cwd(harness, &obj);
        }

        if line_idx < start_line {
            continue;
        }

        if let Some(mut turn) = extract_turn(harness, &obj) {
            turn.line_index = line_idx;
            turns.push(turn);
        }
    }

    Ok(ParsedTranscript {
        harness,
        path: path.to_path_buf(),
        cwd,
        mtime_secs,
        total_lines,
        turns,
    })
}

fn extract_cwd(harness: Harness, obj: &Value) -> Option<String> {
    match harness {
        Harness::Claude => obj.get("cwd").and_then(Value::as_str).map(String::from),
        Harness::Pi => {
            if obj.get("type").and_then(Value::as_str) == Some("session") {
                obj.get("cwd").and_then(Value::as_str).map(String::from)
            } else {
                None
            }
        }
        Harness::Antigravity => None,
    }
}

fn extract_turn(harness: Harness, obj: &Value) -> Option<TranscriptTurn> {
    match harness {
        Harness::Claude => {
            if obj.get("isSidechain").and_then(Value::as_bool) == Some(true) {
                return None;
            }
            let kind = obj.get("type").and_then(Value::as_str)?;
            if kind != "user" && kind != "assistant" {
                return None;
            }
            let msg = obj.get("message")?;
            let role = msg
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or(kind)
                .to_string();
            let text = extract_text_content(msg.get("content")?)?;
            let timestamp = obj
                .get("timestamp")
                .and_then(Value::as_str)
                .map(String::from);
            Some(TranscriptTurn {
                role,
                text,
                timestamp,
                line_index: 0,
            })
        }
        Harness::Antigravity => {
            let kind = obj.get("type").and_then(Value::as_str)?;
            let role = match kind {
                "USER_INPUT" => "user",
                "PLANNER_RESPONSE" => "assistant",
                _ => return None,
            };
            let text = extract_text_content(obj.get("content")?)?;
            let timestamp = obj
                .get("created_at")
                .and_then(Value::as_str)
                .map(String::from);
            Some(TranscriptTurn {
                role: role.to_string(),
                text,
                timestamp,
                line_index: 0,
            })
        }
        Harness::Pi => {
            if obj.get("type").and_then(Value::as_str) != Some("message") {
                return None;
            }
            let msg = obj.get("message")?;
            let role = msg.get("role").and_then(Value::as_str)?;
            if role != "user" && role != "assistant" {
                return None;
            }
            let text = extract_text_content(msg.get("content")?)?;
            let timestamp = obj
                .get("timestamp")
                .and_then(Value::as_str)
                .map(String::from);
            Some(TranscriptTurn {
                role: role.to_string(),
                text,
                timestamp,
                line_index: 0,
            })
        }
    }
}

fn extract_text_content(content: &Value) -> Option<String> {
    match content {
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        }
        Value::Array(items) => {
            let mut parts = Vec::new();
            for item in items {
                if item.get("type").and_then(Value::as_str) == Some("text")
                    && let Some(t) = item.get("text").and_then(Value::as_str)
                {
                    let trimmed = t.trim();
                    if !trimmed.is_empty() {
                        parts.push(trimmed);
                    }
                }
            }
            if parts.is_empty() {
                None
            } else {
                Some(parts.join("\n"))
            }
        }
        _ => None,
    }
}

pub fn render_transcript_chunks(
    turns: &[TranscriptTurn],
    max_chars: usize,
) -> Vec<TranscriptChunk> {
    let mut chunks = Vec::new();
    let mut cur_text = String::new();
    let mut cur_last_line = 0usize;
    let mut cur_ts: Option<String> = None;

    for turn in turns {
        let clipped: String = turn.text.chars().take(1500).collect();
        let line = format!("[{}]: {}\n\n", turn.role, clipped);
        if !cur_text.is_empty() && cur_text.len() + line.len() > max_chars {
            chunks.push(TranscriptChunk {
                text: std::mem::take(&mut cur_text),
                last_line: cur_last_line,
                latest_timestamp: cur_ts.take(),
            });
        }
        cur_text.push_str(&line);
        cur_last_line = turn.line_index;
        if let Some(ts) = &turn.timestamp {
            cur_ts = Some(ts.clone());
        }
    }
    if !cur_text.trim().is_empty() {
        chunks.push(TranscriptChunk {
            text: cur_text,
            last_line: cur_last_line,
            latest_timestamp: cur_ts,
        });
    }
    chunks
}
