use chrono::{Duration, Utc};
use melange_memory::graph::freshness_multiplier;
use melange_memory::{MemoryEngine, MemoryType, RememberInput, Visibility};
use std::time::Instant;
use tempfile::tempdir;

fn make_input(
    slug: &str,
    title: &str,
    body: &str,
    mtype: MemoryType,
    vis: Visibility,
) -> RememberInput {
    RememberInput {
        title: title.into(),
        body: body.into(),
        memory_type: mtype,
        visibility: vis,
        source: format!("synthetic:{slug}"),
        scope: None,
        tags: vec!["synthetic".into()],
        links: vec![],
        slug: Some(slug.into()),
        valid_from: None,
    }
}

#[test]
fn test_1_graph_hop_isolation_never_bridges_through_private_node() {
    let engine = MemoryEngine::open_in_memory(None).unwrap();

    // Work A -> Private Bridge -> Work Hidden
    // Work A -> Work B -> Work C -> Work D (3-hop, should not be pulled by 2-hop)
    engine
        .remember(
            make_input(
                "work/a",
                "Alpha Protocol",
                "Core alpha specification linking [[Private Bridge]] and [[Beta Layer]].",
                MemoryType::Semantic,
                Visibility::WorkSafe,
            ),
            None,
        )
        .unwrap();
    engine
        .remember(
            make_input(
                "private/bridge",
                "Private Bridge",
                "SECRET_CANARY_BRIDGE linking [[Work Hidden]].",
                MemoryType::Emotional,
                Visibility::PrivateOnly,
            ),
            None,
        )
        .unwrap();
    engine
        .remember(
            make_input(
                "work/hidden",
                "Work Hidden",
                "Only reachable through the private bridge.",
                MemoryType::Semantic,
                Visibility::WorkSafe,
            ),
            None,
        )
        .unwrap();
    engine
        .remember(
            make_input(
                "work/b",
                "Beta Layer",
                "Links onward to [[Gamma Layer]].",
                MemoryType::Semantic,
                Visibility::WorkSafe,
            ),
            None,
        )
        .unwrap();
    engine
        .remember(
            make_input(
                "work/c",
                "Gamma Layer",
                "Links onward to [[Delta Layer]].",
                MemoryType::Semantic,
                Visibility::WorkSafe,
            ),
            None,
        )
        .unwrap();
    engine
        .remember(
            make_input(
                "work/d",
                "Delta Layer",
                "Three hops distant from origin.",
                MemoryType::Semantic,
                Visibility::WorkSafe,
            ),
            None,
        )
        .unwrap();

    let res = engine
        .recall("alpha specification", Visibility::WorkSafe, 10, false, None)
        .unwrap();
    let titles: Vec<&str> = res.hits.iter().map(|h| h.title.as_str()).collect();
    assert!(titles.contains(&"Alpha Protocol"));
    assert!(titles.contains(&"Beta Layer"));
    assert!(titles.contains(&"Gamma Layer"));
    // Must NEVER leak Private Bridge OR traverse through it to reach Work Hidden
    assert!(!titles.contains(&"Private Bridge"));
    assert!(!titles.contains(&"Work Hidden"));
    // Must stop at 2 hops (Delta Layer is 3 hops away)
    assert!(!titles.contains(&"Delta Layer"));
}

#[test]
fn test_2_bitemporal_chain_v1_v2_v3_has_no_ghost_hits() {
    let engine = MemoryEngine::open_in_memory(None).unwrap();

    let v1 = engine
        .remember(
            make_input(
                "live/relocation-v1",
                "Relocation Plan",
                "Moving to Seattle in January.",
                MemoryType::Narrative,
                Visibility::PrivateOnly,
            ),
            None,
        )
        .unwrap();
    let (_, v2) = engine
        .supersede(
            &v1.id,
            make_input(
                "live/relocation-v2",
                "Relocation Plan",
                "Moving to London in March.",
                MemoryType::Narrative,
                Visibility::PrivateOnly,
            ),
            None,
        )
        .unwrap();
    let (_, _v3) = engine
        .supersede(
            &v2.slug,
            make_input(
                "live/relocation-v3",
                "Relocation Plan",
                "Moving to Singapore in June.",
                MemoryType::Narrative,
                Visibility::PrivateOnly,
            ),
            None,
        )
        .unwrap();

    // Old terms ("Seattle", "London") must return ZERO active hits
    let seattle = engine
        .recall("Seattle", Visibility::PrivateOnly, 5, false, None)
        .unwrap();
    assert!(seattle.hits.is_empty());
    let london = engine
        .recall("London", Visibility::PrivateOnly, 5, false, None)
        .unwrap();
    assert!(london.hits.is_empty());

    // Current truth ("Relocation") returns ONLY Singapore
    let cur = engine
        .recall("Relocation", Visibility::PrivateOnly, 5, true, None)
        .unwrap();
    assert_eq!(cur.hits.len(), 1);
    assert!(cur.hits[0].body.as_deref().unwrap().contains("Singapore"));

    let st = engine.stats().unwrap();
    assert_eq!(st.total_active, 1);
    assert_eq!(st.total_superseded, 2);
}

#[test]
fn test_3_typed_freshness_decay_curves() {
    let now = Utc::now();
    let old_60d = (now - Duration::days(60)).to_rfc3339();
    let fresh_3d = (now - Duration::days(3)).to_rfc3339();

    // Durable types (Narrative/Semantic) never decay
    assert_eq!(
        freshness_multiplier(&old_60d, MemoryType::Narrative.max_age_days(), now),
        1.0
    );
    // Episodic within 7-day shield stays 1.0
    assert_eq!(
        freshness_multiplier(&fresh_3d, MemoryType::Episodic.max_age_days(), now),
        1.0
    );
    // Episodic at 60 days decays significantly (floor 0.35)
    let ep_old = freshness_multiplier(&old_60d, MemoryType::Episodic.max_age_days(), now);
    assert!((0.35..0.5).contains(&ep_old));
    // Prospective decays faster than Emotional
    let emo_old = freshness_multiplier(&old_60d, MemoryType::Emotional.max_age_days(), now);
    let pro_old = freshness_multiplier(&old_60d, MemoryType::Prospective.max_age_days(), now);
    assert!(pro_old < emo_old);
}

#[test]
fn test_4_adversarial_fts5_queries_never_panic() {
    let engine = MemoryEngine::open_in_memory(None).unwrap();
    engine
        .remember(
            make_input(
                "tech/cpp",
                "C++ & EIP-7702 Notes",
                "Exploring C++20 coroutines and EIP-7702 delegation opcodes.",
                MemoryType::Semantic,
                Visibility::WorkSafe,
            ),
            None,
        )
        .unwrap();

    let tricky_queries = [
        "\"unterminated quote",
        "NOT OR NEAR* ^foo",
        "C++ EIP-7702 foo/bar:baz",
        "🚀🔥 delegation?!",
        "title:hack OR (SELECT * FROM sqlite_master)",
    ];
    for q in tricky_queries {
        let res = engine.recall(q, Visibility::WorkSafe, 5, false, None);
        assert!(res.is_ok(), "query '{q}' failed: {res:?}");
    }

    // Stopword-only / empty queries return BadRequest cleanly (not panic)
    assert!(
        engine
            .recall("the and for", Visibility::WorkSafe, 5, false, None)
            .is_err()
    );
    assert!(
        engine
            .recall("   !!!   ", Visibility::WorkSafe, 5, false, None)
            .is_err()
    );
}

#[test]
fn test_5_hybrid_dense_embeddings_find_zero_lexical_overlap_while_respecting_acl() {
    let engine = MemoryEngine::open_in_memory(None).unwrap();

    // Zero word overlap with "burning out at work"
    engine
        .remember(
            make_input(
                "patterns/exhaustion",
                "Shutdown-Escape Loop",
                "Sustained emotional exhaustion triggers disengaging impulses.",
                MemoryType::Behavioral,
                Visibility::PrivateOnly,
            ),
            Some(("mock-embed-v1", &[0.95, 0.1, 0.0, 0.0])),
        )
        .unwrap();

    engine
        .remember(
            make_input(
                "work/oncall",
                "On-Call Fatigue Playbook",
                "Rotating incident schedules prevents sustained fatigue.",
                MemoryType::Procedural,
                Visibility::WorkSafe,
            ),
            Some(("mock-embed-v1", &[0.85, 0.2, 0.0, 0.0])),
        )
        .unwrap();

    let query_vec = [0.96, 0.09, 0.0, 0.0];

    // Private scope gets BOTH via semantic vector similarity despite zero lexical match
    let priv_res = engine
        .recall(
            "burning out",
            Visibility::PrivateOnly,
            5,
            false,
            Some(("mock-embed-v1", &query_vec[..])),
        )
        .unwrap();
    assert!(priv_res.used_embeddings);
    assert_eq!(priv_res.hits[0].title, "Shutdown-Escape Loop");

    // Work scope MUST ONLY see On-Call Fatigue Playbook (never PrivateOnly Shutdown-Escape Loop!)
    let work_res = engine
        .recall(
            "burning out",
            Visibility::WorkSafe,
            5,
            false,
            Some(("mock-embed-v1", &query_vec[..])),
        )
        .unwrap();
    assert!(work_res.used_embeddings);
    assert_eq!(work_res.hits.len(), 1);
    assert_eq!(work_res.hits[0].title, "On-Call Fatigue Playbook");
}

#[test]
fn test_6_disk_persistence_and_synthetic_wiki_scale_benchmark() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("memory.db");
    let vault_dir = dir.path().join("vault");
    let synth_root = dir.path().join("synth-wiki");

    // Generate 1,000 synthetic Markdown pages across private/work/public folders with 3,000 wikilinks
    let dirs = ["protocols", "tech", "patterns", "relationships", "books"];
    for d in dirs {
        std::fs::create_dir_all(synth_root.join("wiki").join(d)).unwrap();
    }

    for i in 0..1000usize {
        let folder = dirs[i % dirs.len()];
        let link1 = format!("Note-{}", (i + 7) % 1000);
        let link2 = format!("Note-{}", (i + 31) % 1000);
        let link3 = format!("Note-{}", (i + 97) % 1000);
        let topic = match (i / 5) % 5 {
            0 => "consensus merkle witness verification",
            1 => "distributed systems raft replication latency",
            2 => "cognitive reflection calibration experiment",
            3 => "rust async tokio memory safety",
            _ => "spaced repetition fsrs active recall",
        };
        let md = format!(
            "---\ntitle: Note-{i}\ntype: semantic\n---\n\n# Note-{i}\n\nSynthetic knowledge page about {topic}. Links to [[{link1}]], [[{link2}]], and [[{link3}]].\n"
        );
        std::fs::write(
            synth_root
                .join("wiki")
                .join(folder)
                .join(format!("note-{i}.md")),
            md,
        )
        .unwrap();
    }

    let engine = MemoryEngine::open(&db_path, Some(vault_dir.clone())).unwrap();
    let t_idx = Instant::now();
    let indexed = engine
        .index_appledore_wiki(&synth_root, |dir, _| match dir {
            Some("patterns" | "relationships") => Visibility::PrivateOnly,
            Some("protocols" | "tech") => Visibility::WorkSafe,
            _ => Visibility::PublicSafe,
        })
        .unwrap();
    let index_ms = t_idx.elapsed().as_millis();
    assert_eq!(indexed, 1000);

    let st = engine.stats().unwrap();
    assert_eq!(st.total_active, 1000);
    assert!(
        st.total_edges >= 2500,
        "expected >=2500 edges, got {}",
        st.total_edges
    );

    // Measure 50 recall queries
    let queries = [
        "consensus merkle",
        "raft replication",
        "calibration experiment",
        "tokio memory safety",
        "fsrs active recall",
    ];
    let mut times_us = Vec::with_capacity(50);
    for i in 0..50 {
        let q = queries[i % queries.len()];
        let scope = if i % 2 == 0 {
            Visibility::WorkSafe
        } else {
            Visibility::PrivateOnly
        };
        let t0 = Instant::now();
        let res = engine.recall(q, scope, 8, false, None).unwrap();
        times_us.push(t0.elapsed().as_micros());
        assert!(
            !res.hits.is_empty(),
            "empty hits for q='{q}' scope={scope:?}"
        );
        if scope == Visibility::WorkSafe {
            assert!(res.filtered_out_count > 0);
            assert!(
                res.hits
                    .iter()
                    .all(|h| h.visibility <= Visibility::WorkSafe)
            );
        }
    }
    times_us.sort_unstable();
    let p50_ms = times_us[25] as f64 / 1000.0;
    let p95_ms = times_us[47] as f64 / 1000.0;
    println!(
        "[BENCH] 1,000 pages ({} edges) indexed in {}ms | recall p50={:.2}ms p95={:.2}ms",
        st.total_edges, index_ms, p50_ms, p95_ms
    );

    // Drop & reopen from disk to verify persistence
    drop(engine);
    let reopened = MemoryEngine::open(&db_path, Some(vault_dir)).unwrap();
    let st2 = reopened.stats().unwrap();
    assert_eq!(st2.total_active, 1000);
    assert_eq!(st2.total_edges, st.total_edges);
    let check = reopened
        .recall("tokio memory safety", Visibility::WorkSafe, 5, false, None)
        .unwrap();
    assert!(!check.hits.is_empty());
}
