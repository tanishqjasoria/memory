use crate::mcp::AppState;
use melange_memory::{RecallHit, query_content_terms};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

const FOLLOW_UP_MAX_TERMS: usize = 3;
const CONTEXT_CHARS: usize = 400;
const TRANSCRIPT_TAIL_BYTES: u64 = 512 * 1024;

#[derive(Debug, Clone, Copy)]
pub struct HookGate {
    pub min_score: f64,
    pub min_sim: f64,
}

impl HookGate {
    pub fn admits(&self, hit: &RecallHit) -> bool {
        hit.id_match || (hit.score >= self.min_score && hit.sim.unwrap_or(0.0) >= self.min_sim)
    }
}

pub fn is_follow_up(prompt: &str) -> bool {
    query_content_terms(prompt).len() <= FOLLOW_UP_MAX_TERMS
}

pub fn build_query(prompt: &str, context: Option<&str>) -> String {
    let prompt = prompt.trim();
    match context.map(str::trim).filter(|c| !c.is_empty()) {
        Some(ctx) if is_follow_up(prompt) => {
            let excerpt: String = ctx.chars().take(CONTEXT_CHARS).collect();
            format!("{prompt}\n{excerpt}")
        }
        _ => prompt.to_string(),
    }
}

pub async fn candidates(
    state: &AppState,
    policy_name: &str,
    query: &str,
    limit: usize,
) -> Result<Vec<RecallHit>, Box<dyn std::error::Error>> {
    let resolved = state.config.resolve_policy(policy_name)?;
    let scope_refs: Vec<&str> = resolved.read_scopes.iter().map(String::as_str).collect();
    let qvec = if state.embedder.is_enabled() {
        state.embedder.embed(query).await.ok().flatten()
    } else {
        None
    };
    let model_name = state.embedder.model_name();
    let res = state.engine.recall_in_scopes(
        query,
        resolved.visibility,
        &scope_refs,
        limit,
        false,
        qvec.as_deref().map(|v| (model_name, v)),
    )?;
    Ok(res.hits)
}

pub fn last_assistant_text(transcript_path: &Path) -> Option<String> {
    let mut file = std::fs::File::open(transcript_path).ok()?;
    let len = file.metadata().ok()?.len();
    let start = len.saturating_sub(TRANSCRIPT_TAIL_BYTES);
    file.seek(SeekFrom::Start(start)).ok()?;
    let mut buf = Vec::new();
    file.read_to_end(&mut buf).ok()?;
    let text = String::from_utf8_lossy(&buf);
    text.lines()
        .rev()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .filter(|v| v.get("type").and_then(serde_json::Value::as_str) == Some("assistant"))
        .find_map(|v| {
            let joined = v
                .pointer("/message/content")?
                .as_array()?
                .iter()
                .filter(|c| c.get("type").and_then(serde_json::Value::as_str) == Some("text"))
                .filter_map(|c| c.get("text").and_then(serde_json::Value::as_str))
                .collect::<Vec<_>>()
                .join(" ");
            (!joined.trim().is_empty()).then_some(joined)
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hit(score: f64, sim: Option<f64>, id_match: bool) -> RecallHit {
        serde_json::from_value(serde_json::json!({
            "id": "x", "slug": "s", "title": "t", "memory_type": "semantic",
            "visibility": "work_safe", "scope": "global", "source": "src",
            "score": score, "via_hop": 0, "sim": sim, "id_match": id_match,
            "snippet": "", "body": null
        }))
        .unwrap()
    }

    #[test]
    fn gate_requires_score_and_similarity_unless_an_identifier_matched() {
        let gate = HookGate {
            min_score: 100.0,
            min_sim: 0.7,
        };
        assert!(gate.admits(&hit(150.0, Some(0.8), false)));
        assert!(!gate.admits(&hit(150.0, Some(0.6), false)));
        assert!(!gate.admits(&hit(90.0, Some(0.9), false)));
        assert!(!gate.admits(&hit(150.0, None, false)));
        assert!(gate.admits(&hit(10.0, None, true)));
    }

    #[test]
    fn short_prompts_borrow_the_previous_turn_and_long_ones_do_not() {
        let ctx = "The Pomelo board sync found two mismatches.";
        assert_eq!(
            build_query("lets do it", Some(ctx)),
            format!("lets do it\n{ctx}")
        );
        let long = "why does the clickhouse card_events sync lag a week";
        assert_eq!(build_query(long, Some(ctx)), long);
        assert_eq!(build_query("lets do it", None), "lets do it");
        assert_eq!(build_query("lets do it", Some("   ")), "lets do it");
    }

    #[test]
    fn last_assistant_text_reads_the_latest_text_turn() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.jsonl");
        let lines = [
            r#"{"type":"assistant","message":{"content":[{"type":"text","text":"first"}]}}"#,
            r#"{"type":"user","message":{"content":"ok"}}"#,
            r#"{"type":"assistant","message":{"content":[{"type":"text","text":"second"},{"type":"tool_use","name":"Bash"}]}}"#,
            r#"{"type":"assistant","message":{"content":[{"type":"tool_use","name":"Read"}]}}"#,
            "not json",
        ];
        std::fs::write(&path, lines.join("\n")).unwrap();
        assert_eq!(last_assistant_text(&path).as_deref(), Some("second"));
        assert_eq!(last_assistant_text(&dir.path().join("missing.jsonl")), None);
    }
}
