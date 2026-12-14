use crate::hook::{HookGate, build_query, candidates};
use crate::mcp::AppState;
use melange_memory::{MemoryError, RecallHit};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct EvalCase {
    pub id: String,
    #[serde(default = "default_kind")]
    pub kind: String,
    pub prompt: String,
    #[serde(default)]
    pub context: String,
    #[serde(default)]
    pub relevant: Vec<String>,
}

fn default_kind() -> String {
    "prompt".into()
}

#[derive(Debug, Clone)]
pub struct EvalRun {
    pub case: EvalCase,
    pub hits: Vec<RecallHit>,
}

#[derive(Debug, Clone, Serialize)]
pub struct GateReport {
    pub min_score: f64,
    pub min_sim: f64,
    pub injected: usize,
    pub useful: usize,
    pub precision: f64,
    pub coverage: f64,
    pub covered_prompts: usize,
    pub answerable_prompts: usize,
    pub noise_only_prompts: usize,
    pub rule_hits: usize,
    pub rule_cases: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct InjectedHit {
    pub case: String,
    pub slug: String,
    pub score: f64,
    pub sim: Option<f64>,
    pub id_match: bool,
    pub useful: bool,
}

pub fn load_cases(path: &Path) -> Result<Vec<EvalCase>, Box<dyn std::error::Error>> {
    let raw = std::fs::read_to_string(path)?;
    raw.lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
        .map(|(i, l)| {
            serde_json::from_str::<EvalCase>(l)
                .map_err(|e| format!("{}:{}: {e}", path.display(), i + 1).into())
        })
        .collect()
}

pub async fn run_cases(
    state: &AppState,
    policy: &str,
    cases: Vec<EvalCase>,
    limit: usize,
    use_context: bool,
) -> Result<Vec<EvalRun>, Box<dyn std::error::Error>> {
    state.config.resolve_policy(policy)?;
    let mut runs = Vec::with_capacity(cases.len());
    for case in cases {
        let ctx = use_context.then_some(case.context.as_str());
        let query = build_query(&case.prompt, ctx);
        let hits = match candidates(state, policy, &query, limit).await {
            Ok(hits) => hits,
            Err(e)
                if matches!(
                    e.downcast_ref::<MemoryError>(),
                    Some(MemoryError::BadRequest(_))
                ) =>
            {
                Vec::new()
            }
            Err(e) => return Err(e),
        };
        runs.push(EvalRun { case, hits });
    }
    Ok(runs)
}

pub fn injected(runs: &[EvalRun], gate: HookGate) -> Vec<InjectedHit> {
    runs.iter()
        .flat_map(|run| {
            run.hits
                .iter()
                .filter(move |h| gate.admits(h))
                .map(move |h| InjectedHit {
                    case: run.case.id.clone(),
                    slug: h.slug.clone(),
                    score: h.score,
                    sim: h.sim,
                    id_match: h.id_match,
                    useful: run.case.relevant.contains(&h.slug),
                })
        })
        .collect()
}

pub fn score_gate(runs: &[EvalRun], gate: HookGate) -> GateReport {
    let hits = injected(runs, gate);
    let useful = hits.iter().filter(|h| h.useful).count();
    let injected_cases: BTreeSet<&str> = hits.iter().map(|h| h.case.as_str()).collect();
    let useful_cases: BTreeSet<&str> = hits
        .iter()
        .filter(|h| h.useful)
        .map(|h| h.case.as_str())
        .collect();
    let answerable: Vec<&EvalRun> = runs
        .iter()
        .filter(|r| r.case.kind == "prompt" && !r.case.relevant.is_empty())
        .collect();
    let covered = answerable
        .iter()
        .filter(|r| useful_cases.contains(r.case.id.as_str()))
        .count();
    let rules: Vec<&EvalRun> = runs.iter().filter(|r| r.case.kind == "rule").collect();
    let rule_hits = rules
        .iter()
        .filter(|r| useful_cases.contains(r.case.id.as_str()))
        .count();
    GateReport {
        min_score: gate.min_score,
        min_sim: gate.min_sim,
        injected: hits.len(),
        useful,
        precision: ratio(useful, hits.len()),
        coverage: ratio(covered, answerable.len()),
        covered_prompts: covered,
        answerable_prompts: answerable.len(),
        noise_only_prompts: injected_cases.difference(&useful_cases).count(),
        rule_hits,
        rule_cases: rules.len(),
    }
}

fn ratio(num: usize, den: usize) -> f64 {
    if den == 0 {
        0.0
    } else {
        ((num as f64 / den as f64) * 1000.0).round() / 1000.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hit(slug: &str, score: f64, sim: f64) -> RecallHit {
        serde_json::from_value(serde_json::json!({
            "id": slug, "slug": slug, "title": slug, "memory_type": "semantic",
            "visibility": "work_safe", "scope": "global", "source": "src",
            "score": score, "via_hop": 0, "sim": sim, "id_match": false,
            "snippet": "", "body": null
        }))
        .unwrap()
    }

    fn run(id: &str, kind: &str, relevant: &[&str], hits: Vec<RecallHit>) -> EvalRun {
        EvalRun {
            case: EvalCase {
                id: id.into(),
                kind: kind.into(),
                prompt: "p".into(),
                context: String::new(),
                relevant: relevant.iter().map(|s| s.to_string()).collect(),
            },
            hits,
        }
    }

    #[test]
    fn score_gate_counts_precision_coverage_noise_and_rules() {
        let runs = vec![
            run(
                "a",
                "prompt",
                &["good"],
                vec![hit("good", 200.0, 0.8), hit("bad", 150.0, 0.75)],
            ),
            run("b", "prompt", &["missed"], vec![hit("other", 90.0, 0.9)]),
            run("c", "prompt", &[], vec![hit("noise", 160.0, 0.72)]),
            run("r", "rule", &["rule"], vec![hit("rule", 130.0, 0.7)]),
        ];
        let report = score_gate(
            &runs,
            HookGate {
                min_score: 120.0,
                min_sim: 0.7,
            },
        );
        assert_eq!(report.injected, 4);
        assert_eq!(report.useful, 2);
        assert_eq!(report.precision, 0.5);
        assert_eq!(report.answerable_prompts, 2);
        assert_eq!(report.covered_prompts, 1);
        assert_eq!(report.coverage, 0.5);
        assert_eq!(report.noise_only_prompts, 1);
        assert_eq!((report.rule_hits, report.rule_cases), (1, 1));
    }

    #[test]
    fn empty_runs_report_zero_ratios() {
        let report = score_gate(
            &[],
            HookGate {
                min_score: 0.0,
                min_sim: 0.0,
            },
        );
        assert_eq!(
            (report.injected, report.precision, report.coverage),
            (0, 0.0, 0.0)
        );
    }

    #[test]
    fn load_cases_reports_the_bad_line() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("c.jsonl");
        std::fs::write(
            &path,
            "{\"id\":\"a\",\"prompt\":\"x\",\"relevant\":[\"s\"]}\n\n{bad\n",
        )
        .unwrap();
        let err = load_cases(&path).unwrap_err().to_string();
        assert!(err.contains("c.jsonl:3"), "{err}");
        std::fs::write(&path, "{\"id\":\"a\",\"prompt\":\"x\"}\n").unwrap();
        let cases = load_cases(&path).unwrap();
        assert_eq!(
            (cases[0].kind.as_str(), cases[0].relevant.len()),
            ("prompt", 0)
        );
    }
}
