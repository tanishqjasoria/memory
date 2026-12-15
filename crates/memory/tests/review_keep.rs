use melange_memory::{
    MemoryEngine, MemoryError, MemoryType, QueueProcedureInput, RememberInput, Visibility,
};

fn engine_with_queued_item(visibility: Visibility) -> (MemoryEngine, String) {
    let engine = MemoryEngine::open_in_memory(None).unwrap();
    engine
        .remember(
            RememberInput {
                title: "Original fact".into(),
                body: "The job runs hourly.".into(),
                memory_type: MemoryType::Semantic,
                visibility: Visibility::WorkSafe,
                source: "seed".into(),
                scope: Some("team".into()),
                tags: vec![],
                links: vec![],
                slug: Some("seed/original".into()),
                valid_from: None,
            },
            None,
        )
        .unwrap();
    let queued = engine
        .queue_procedure(QueueProcedureInput {
            title: "Neighbouring fact".into(),
            body: "The job writes a log.".into(),
            scope: "team".into(),
            visibility,
            source: "transcript:test".into(),
            tags: vec!["jobs".into()],
            supersedes_slug: Some("seed/original".into()),
            rationale: "Near match".into(),
        })
        .unwrap();
    (engine, queued.id)
}

fn active_count(engine: &MemoryEngine) -> usize {
    engine.stats().unwrap().total_active
}

#[test]
fn keep_stores_item_without_superseding_its_match() {
    let (engine, id) = engine_with_queued_item(Visibility::WorkSafe);

    let (item, record) = engine
        .keep_procedure(&id, Visibility::WorkSafe, &["team"], None)
        .unwrap();

    assert_eq!(item.status, "kept");
    assert!(item.decided_at.is_some());
    assert_eq!(record.memory_type, MemoryType::Semantic);
    assert_eq!(record.source, "transcript:test");
    assert_eq!(record.scope, "team");
    assert_eq!(record.tags, vec!["jobs".to_string()]);
    assert_eq!(active_count(&engine), 2);
    let pending = engine
        .list_pending_procedures(Visibility::WorkSafe, &["team"], Some("pending"), 10)
        .unwrap();
    assert!(pending.is_empty());
}

#[test]
fn approve_still_supersedes_the_match() {
    let (engine, id) = engine_with_queued_item(Visibility::WorkSafe);
    engine
        .approve_procedure(&id, Visibility::WorkSafe, &["team"], None)
        .unwrap();
    assert_eq!(active_count(&engine), 1);
}

#[test]
fn keep_refuses_an_item_that_was_already_decided() {
    let (engine, id) = engine_with_queued_item(Visibility::WorkSafe);
    engine.reject_procedure(&id, &["team"]).unwrap();
    let result = engine.keep_procedure(&id, Visibility::WorkSafe, &["team"], None);
    assert!(matches!(result, Err(MemoryError::BadRequest(_))));
    assert_eq!(active_count(&engine), 1);
}

#[test]
fn keep_respects_visibility_and_scope() {
    let (engine, id) = engine_with_queued_item(Visibility::PrivateOnly);
    let hidden = engine.keep_procedure(&id, Visibility::WorkSafe, &["team"], None);
    assert!(matches!(hidden, Err(MemoryError::NotFound(_))));
    let out_of_scope = engine.keep_procedure(&id, Visibility::PrivateOnly, &["other"], None);
    assert!(out_of_scope.is_err());
    assert_eq!(active_count(&engine), 1);
}
