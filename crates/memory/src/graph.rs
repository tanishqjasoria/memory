use chrono::{DateTime, Utc};
use std::collections::{HashMap, HashSet};

/// Extract all `[[Wikilink]]` targets (handling `[[Target|Alias]]` and `#heading`).
pub fn extract_wikilinks(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let bytes = text.as_bytes();
    let mut i = 0;

    while i + 3 < bytes.len() {
        if bytes[i] == b'['
            && bytes[i + 1] == b'['
            && let Some(rel_end) = text[i + 2..].find("]]")
        {
            let inner = &text[i + 2..i + 2 + rel_end];
            let target = inner
                .split('|')
                .next()
                .unwrap_or("")
                .split('#')
                .next()
                .unwrap_or("")
                .trim();
            if !target.is_empty() && target.len() <= 120 {
                let norm = normalize_link_key(target);
                if seen.insert(norm.clone()) {
                    out.push(norm);
                }
            }
            i += 2 + rel_end + 2;
            continue;
        }
        i += 1;
    }
    out
}

pub fn normalize_link_key(raw: &str) -> String {
    raw.trim()
        .trim_end_matches(".md")
        .to_ascii_lowercase()
        .replace(['_', ' '], "-")
}

pub fn extract_entity_anchors(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let tokens: Vec<&str> = text
        .split(|c: char| !c.is_alphanumeric() && c != '-' && c != '#')
        .filter(|t| !t.is_empty())
        .collect();

    for (idx, &tok) in tokens.iter().enumerate() {
        let upper = tok.to_ascii_uppercase();
        for prefix in ["TXN-", "CX-", "ENG-"] {
            if let Some(num) = upper.strip_prefix(prefix)
                && num.len() >= 2
                && num.len() <= 6
                && num.chars().all(|c| c.is_ascii_digit())
            {
                let key = format!("ticket:{prefix}{num}");
                if seen.insert(key.clone()) {
                    out.push(key);
                }
            }
        }
        if tok.eq_ignore_ascii_case("rule")
            && let Some(&next) = tokens.get(idx + 1)
        {
            let digits = next.trim_start_matches('#');
            if digits.len() >= 4 && digits.len() <= 6 && digits.chars().all(|c| c.is_ascii_digit())
            {
                let key = format!("rule:{digits}");
                if seen.insert(key.clone()) {
                    out.push(key);
                }
            }
        }
    }
    out
}

/// Freshness multiplier in `[0.35, 1.0]`.
/// - `max_age_days == None` -> `1.0` (durable knowledge never decays)
/// - Within 7-day reinforcement shield -> `1.0`
/// - Beyond `max_age_days` -> exponential decay down to floor `0.35`
pub fn freshness_multiplier(
    reinforced_at: &str,
    max_age_days: Option<f64>,
    now: DateTime<Utc>,
) -> f64 {
    let Some(max_age) = max_age_days else {
        return 1.0;
    };
    let Ok(dt) = DateTime::parse_from_rfc3339(reinforced_at) else {
        return 1.0;
    };
    let age_days = (now - dt.with_timezone(&Utc)).num_seconds().max(0) as f64 / 86_400.0;
    if age_days <= 7.0 {
        return 1.0;
    }
    let excess = (age_days - 7.0) / max_age.max(1.0);
    (0.5_f64.powf(excess)).max(0.35)
}

/// 2-hop graph spreading activation over allowed (visibility-filtered) nodes.
///
/// `direct_scores`: map of `node_id -> base_score`
/// `adjacency`: map of `node_id -> neighbor node_ids` (already restricted to visibility-allowed nodes!)
///
/// Returns `node_id -> (combined_score, min_hop)` where hop 0 = direct, 1 = 1-hop, 2 = 2-hop.
pub fn spread_activation(
    direct_scores: &HashMap<String, f64>,
    adjacency: &HashMap<String, Vec<String>>,
    hop1_decay: f64,
    hop2_decay: f64,
) -> HashMap<String, (f64, u8)> {
    let mut scores: HashMap<String, (f64, u8)> = HashMap::new();
    for (id, &s) in direct_scores {
        scores.insert(id.clone(), (s, 0));
    }

    // Hop 1
    let mut hop1_contrib: HashMap<String, f64> = HashMap::new();
    for (src, &base_score) in direct_scores {
        let Some(neighbors) = adjacency.get(src) else {
            continue;
        };
        if neighbors.is_empty() {
            continue;
        }
        let fanout_norm = (neighbors.len() as f64).sqrt();
        let pulse = (base_score * hop1_decay) / fanout_norm;
        for dst in neighbors {
            if dst == src {
                continue;
            }
            *hop1_contrib.entry(dst.clone()).or_insert(0.0) += pulse;
            scores
                .entry(dst.clone())
                .and_modify(|(sc, _)| *sc += pulse)
                .or_insert((pulse, 1));
        }
    }

    // Hop 2
    for (mid, &mid_pulse) in &hop1_contrib {
        let Some(neighbors) = adjacency.get(mid) else {
            continue;
        };
        if neighbors.is_empty() {
            continue;
        }
        let fanout_norm = (neighbors.len() as f64).sqrt();
        let pulse2 = (mid_pulse * hop2_decay) / fanout_norm;
        for dst in neighbors {
            if dst == mid {
                continue;
            }
            scores
                .entry(dst.clone())
                .and_modify(|(sc, _)| *sc += pulse2)
                .or_insert((pulse2, 2));
        }
    }

    scores
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_wikilinks_with_aliases_and_headings() {
        let links = extract_wikilinks(
            "Connected to [[Writing as Thinking]] and [[EIP-7702#Gas|7702 spec]] and [[Writing as Thinking]].",
        );
        assert_eq!(links, vec!["writing-as-thinking", "eip-7702"]);
    }

    #[test]
    fn spreading_activation_reaches_two_hops() {
        let mut direct = HashMap::new();
        direct.insert("a".into(), 10.0);
        let mut adj = HashMap::new();
        adj.insert("a".into(), vec!["b".into()]);
        adj.insert("b".into(), vec!["c".into()]);

        let res = spread_activation(&direct, &adj, 0.35, 0.25);
        assert_eq!(res["a"].1, 0);
        assert_eq!(res["b"].1, 1);
        assert_eq!(res["c"].1, 2);
        assert!(res["a"].0 > res["b"].0);
        assert!(res["b"].0 > res["c"].0);
    }

    #[test]
    fn extracts_ticket_and_rule_entity_anchors() {
        let anchors =
            extract_entity_anchors("Investigated TXN-10015 and CX-442 for Sardine rule 6468.");
        assert_eq!(
            anchors,
            vec!["ticket:TXN-10015", "ticket:CX-442", "rule:6468"]
        );
    }
}
