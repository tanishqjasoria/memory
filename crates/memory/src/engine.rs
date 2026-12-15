use crate::embed::{EmbeddingBackend, cosine_similarity, decode_f32_le, encode_f32_le};
use crate::graph::{
    extract_entity_anchors, extract_wikilinks, freshness_multiplier, normalize_link_key,
    spread_activation,
};
use crate::types::{
    AttachmentSummary, ContradictionCandidate, DEFAULT_SCOPE, DedupReport, IndexReport,
    IngestionWatermark, MemoryError, MemoryRecord, MemoryStats, MemoryType, PendingProcedure,
    QueueProcedureInput, RecallHit, RecallResult, RememberInput, Visibility, normalize_scope,
};
use chrono::Utc;
use rusqlite::types::Value as SqlValue;
use rusqlite::{Connection, OptionalExtension, params, params_from_iter};
use std::collections::{HashMap, HashSet};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use uuid::Uuid;

pub struct MemoryEngine {
    conn: Mutex<Connection>,
    /// Optional plain-text vault dir for live buffer.md & archive/YYYY-MM-DD.md (file-over-app).
    vault_dir: Option<PathBuf>,
}

impl MemoryEngine {
    pub fn open(db_path: &Path, vault_dir: Option<PathBuf>) -> Result<Self, MemoryError> {
        if let Some(parent) = db_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        if let Some(vd) = &vault_dir {
            std::fs::create_dir_all(vd.join("archive"))?;
            std::fs::create_dir_all(vd.join("concepts"))?;
        }
        let conn = Connection::open(db_path)?;
        let engine = Self {
            conn: Mutex::new(conn),
            vault_dir,
        };
        engine.init_schema()?;
        Ok(engine)
    }

    pub fn open_in_memory(vault_dir: Option<PathBuf>) -> Result<Self, MemoryError> {
        if let Some(vd) = &vault_dir {
            std::fs::create_dir_all(vd.join("archive"))?;
            std::fs::create_dir_all(vd.join("concepts"))?;
        }
        let conn = Connection::open_in_memory()?;
        let engine = Self {
            conn: Mutex::new(conn),
            vault_dir,
        };
        engine.init_schema()?;
        Ok(engine)
    }

    fn init_schema(&self) -> Result<(), MemoryError> {
        let conn = self.conn.lock().expect("memory db lock poisoned");
        conn.execute_batch(
            r#"
            PRAGMA journal_mode = WAL;
            PRAGMA busy_timeout = 5000;
            PRAGMA foreign_keys = ON;

            CREATE TABLE IF NOT EXISTS memory_nodes (
                id TEXT PRIMARY KEY,
                slug TEXT NOT NULL UNIQUE,
                title TEXT NOT NULL,
                body TEXT NOT NULL,
                summary TEXT NOT NULL,
                memory_type TEXT NOT NULL,
                visibility INTEGER NOT NULL,
                scope TEXT NOT NULL DEFAULT 'global',
                source TEXT NOT NULL,
                tags_json TEXT NOT NULL DEFAULT '[]',
                links_json TEXT NOT NULL DEFAULT '[]',
                valid_from TEXT NOT NULL,
                superseded_by TEXT,
                reinforced_at TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
                node_id UNINDEXED,
                title,
                summary,
                body,
                tags,
                tokenize='porter unicode61'
            );

            CREATE TABLE IF NOT EXISTS memory_edges (
                src_id TEXT NOT NULL,
                dst_id TEXT NOT NULL,
                weight REAL NOT NULL DEFAULT 1.0,
                PRIMARY KEY (src_id, dst_id),
                FOREIGN KEY (src_id) REFERENCES memory_nodes(id) ON DELETE CASCADE,
                FOREIGN KEY (dst_id) REFERENCES memory_nodes(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS memory_embeddings (
                node_id TEXT PRIMARY KEY,
                model TEXT NOT NULL,
                dims INTEGER NOT NULL,
                vec_blob BLOB NOT NULL,
                FOREIGN KEY (node_id) REFERENCES memory_nodes(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS attachment_summaries (
                id TEXT PRIMARY KEY,
                file_path TEXT NOT NULL,
                mime_type TEXT NOT NULL,
                summary TEXT NOT NULL,
                extracted_facts_json TEXT NOT NULL DEFAULT '[]',
                visibility INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS ingestion_watermarks (
                source_path TEXT PRIMARY KEY,
                harness TEXT NOT NULL,
                last_line INTEGER NOT NULL,
                last_mtime_secs INTEGER NOT NULL,
                scope TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS pending_procedures (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                body TEXT NOT NULL,
                scope TEXT NOT NULL,
                visibility INTEGER NOT NULL,
                source TEXT NOT NULL,
                tags_json TEXT NOT NULL DEFAULT '[]',
                supersedes_slug TEXT,
                rationale TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'pending',
                created_at TEXT NOT NULL,
                decided_at TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_memory_vis_active ON memory_nodes(visibility, superseded_by);
            CREATE INDEX IF NOT EXISTS idx_memory_slug ON memory_nodes(slug);
            CREATE INDEX IF NOT EXISTS idx_memory_edges_src ON memory_edges(src_id);
            CREATE INDEX IF NOT EXISTS idx_memory_edges_dst ON memory_edges(dst_id);
            CREATE INDEX IF NOT EXISTS idx_pending_proc_status ON pending_procedures(status, scope);
            "#,
        )?;
        let has_scope = {
            let mut stmt = conn.prepare("PRAGMA table_info(memory_nodes)")?;
            let cols = stmt.query_map([], |r| r.get::<_, String>(1))?;
            let mut found = false;
            for col in cols {
                if col? == "scope" {
                    found = true;
                    break;
                }
            }
            found
        };
        if !has_scope {
            conn.execute(
                "ALTER TABLE memory_nodes ADD COLUMN scope TEXT NOT NULL DEFAULT 'global'",
                [],
            )?;
        }
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memory_scope_active ON memory_nodes(scope, superseded_by)",
            [],
        )?;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Write path: remember, supersede, embeddings, appledore indexing
    // -----------------------------------------------------------------------

    pub fn remember(
        &self,
        input: RememberInput,
        embedding: Option<(&str, &[f32])>,
    ) -> Result<MemoryRecord, MemoryError> {
        self.remember_internal(None, None, input, embedding, true)
    }

    pub fn remember_scoped(
        &self,
        max_scope: Visibility,
        input: RememberInput,
        embedding: Option<(&str, &[f32])>,
    ) -> Result<MemoryRecord, MemoryError> {
        self.remember_internal(Some(max_scope), None, input, embedding, true)
    }

    pub fn remember_in_scope(
        &self,
        max_visibility: Visibility,
        scope: &str,
        mut input: RememberInput,
        embedding: Option<(&str, &[f32])>,
    ) -> Result<MemoryRecord, MemoryError> {
        let normalized = normalize_scope(scope);
        input.scope = Some(normalized.clone());
        self.remember_internal(
            Some(max_visibility),
            Some(&normalized),
            input,
            embedding,
            true,
        )
    }

    fn remember_internal(
        &self,
        max_scope: Option<Visibility>,
        enforce_scope: Option<&str>,
        mut input: RememberInput,
        embedding: Option<(&str, &[f32])>,
        rebuild_edges: bool,
    ) -> Result<MemoryRecord, MemoryError> {
        if input.title.trim().is_empty() || input.body.trim().is_empty() {
            return Err(MemoryError::BadRequest(
                "memory title and body cannot be empty".into(),
            ));
        }
        if let Some(scope) = max_scope
            && input.visibility > scope
        {
            input.visibility = scope;
        }
        let scope = match enforce_scope {
            Some(s) => normalize_scope(s),
            None => input
                .scope
                .as_deref()
                .map(normalize_scope)
                .unwrap_or_else(|| DEFAULT_SCOPE.to_string()),
        };
        let now = Utc::now();
        let now_str = now.to_rfc3339();
        let valid_from_str = input
            .valid_from
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&now_str)
            .to_string();
        let mut links = extract_wikilinks(&input.body);
        for l in &input.links {
            let norm = normalize_link_key(l);
            if !norm.is_empty() && !links.contains(&norm) {
                links.push(norm);
            }
        }
        let summary = build_summary(&input.body, 240);
        let slug = input
            .slug
            .as_deref()
            .map(normalize_link_key)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| {
                let base = normalize_link_key(&input.title);
                let short = &Uuid::new_v4().to_string()[..8];
                format!("live/{base}-{short}")
            });

        let rec = self.upsert_node_internal(
            slug,
            input.title,
            input.body,
            summary,
            input.memory_type,
            input.visibility,
            scope,
            input.source,
            input.tags,
            links,
            &now_str,
            &valid_from_str,
            embedding,
            max_scope,
            enforce_scope,
        )?;

        self.append_plain_text_log(&rec, now)?;
        if rebuild_edges {
            self.rebuild_edges()?;
        }
        Ok(rec)
    }

    pub fn supersede(
        &self,
        old_id_or_slug: &str,
        replacement: RememberInput,
        embedding: Option<(&str, &[f32])>,
    ) -> Result<(String, MemoryRecord), MemoryError> {
        self.supersede_internal(old_id_or_slug, None, &[], None, replacement, embedding)
    }

    pub fn supersede_scoped(
        &self,
        old_id_or_slug: &str,
        max_scope: Visibility,
        replacement: RememberInput,
        embedding: Option<(&str, &[f32])>,
    ) -> Result<(String, MemoryRecord), MemoryError> {
        self.supersede_internal(
            old_id_or_slug,
            Some(max_scope),
            &[],
            None,
            replacement,
            embedding,
        )
    }

    pub fn supersede_in_scopes(
        &self,
        old_id_or_slug: &str,
        max_visibility: Visibility,
        _allowed_scopes: &[&str],
        write_scope: &str,
        mut replacement: RememberInput,
        embedding: Option<(&str, &[f32])>,
    ) -> Result<(String, MemoryRecord), MemoryError> {
        let normalized_write = normalize_scope(write_scope);
        replacement.scope = Some(normalized_write.clone());
        let write_only = [normalized_write.as_str()];
        self.supersede_internal(
            old_id_or_slug,
            Some(max_visibility),
            &write_only,
            Some(&normalized_write),
            replacement,
            embedding,
        )
    }

    fn supersede_internal(
        &self,
        old_id_or_slug: &str,
        max_scope: Option<Visibility>,
        allowed_scopes: &[&str],
        enforce_write_scope: Option<&str>,
        replacement: RememberInput,
        embedding: Option<(&str, &[f32])>,
    ) -> Result<(String, MemoryRecord), MemoryError> {
        let normalized_allowed = normalize_scope_list(allowed_scopes);
        let (old_id, old_slug): (String, String) = {
            let conn = self.conn.lock().expect("memory db lock poisoned");
            let mut sql = String::from(
                "SELECT id, slug FROM memory_nodes WHERE (id = ?1 OR slug = ?1) AND superseded_by IS NULL",
            );
            let mut bind: Vec<SqlValue> = vec![SqlValue::from(old_id_or_slug.to_string())];
            if let Some(scope) = max_scope {
                bind.push(SqlValue::from(scope as i64));
                sql.push_str(&format!(" AND visibility <= ?{}", bind.len()));
            }
            if !normalized_allowed.is_empty() {
                let offset = bind.len() + 1;
                let ph = scope_placeholders(offset, normalized_allowed.len());
                sql.push_str(&format!(" AND scope IN ({ph})"));
                for s in &normalized_allowed {
                    bind.push(SqlValue::from(s.clone()));
                }
            }
            conn.query_row(&sql, params_from_iter(bind), |r| Ok((r.get(0)?, r.get(1)?)))
                .optional()?
                .ok_or_else(|| MemoryError::NotFound(format!("active memory '{old_id_or_slug}'")))?
        };
        if replacement.slug.as_deref().map(normalize_link_key) == Some(old_slug.clone()) {
            return Err(MemoryError::BadRequest(format!(
                "replacement for '{old_slug}' must use a new slug (omit slug to auto-generate one)"
            )));
        }

        let new_rec = self.remember_internal(
            max_scope,
            enforce_write_scope,
            replacement,
            embedding,
            false,
        )?;
        {
            let conn = self.conn.lock().expect("memory db lock poisoned");
            conn.execute(
                "UPDATE memory_nodes SET superseded_by = ?2 WHERE id = ?1",
                params![old_id, new_rec.id],
            )?;
            conn.execute("DELETE FROM memory_fts WHERE node_id = ?1", params![old_id])?;
        }
        self.rebuild_edges()?;
        Ok((old_id, new_rec))
    }

    /// Store or replace the dense vector embedding for an existing memory node.
    pub fn upsert_embedding(
        &self,
        node_id: &str,
        model: &str,
        vec: &[f32],
    ) -> Result<(), MemoryError> {
        let blob = encode_f32_le(vec);
        let conn = self.conn.lock().expect("memory db lock poisoned");
        conn.execute(
            "INSERT OR REPLACE INTO memory_embeddings (node_id, model, dims, vec_blob) VALUES (?1, ?2, ?3, ?4)",
            params![node_id, model, vec.len() as i64, blob],
        )?;
        Ok(())
    }

    /// Return `(node_id, text_to_embed)` for active nodes missing an embedding for `model`.
    pub fn nodes_missing_embeddings(
        &self,
        model: &str,
        limit: usize,
    ) -> Result<Vec<(String, String)>, MemoryError> {
        let conn = self.conn.lock().expect("memory db lock poisoned");
        let mut stmt = conn.prepare(
            r#"SELECT n.id, n.title, n.summary, n.body
               FROM memory_nodes n
               LEFT JOIN memory_embeddings e ON e.node_id = n.id AND e.model = ?1
               WHERE n.superseded_by IS NULL AND e.node_id IS NULL
               LIMIT ?2"#,
        )?;
        let rows = stmt.query_map(params![model, limit as i64], |r| {
            let id: String = r.get(0)?;
            let title: String = r.get(1)?;
            let summary: String = r.get(2)?;
            let body: String = r.get(3)?;
            Ok((id, embedding_text(&title, &summary, &body)))
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Embed every active node missing a vector for `backend`'s model, `batch_size` at a time.
    ///
    /// Stops at the first embedding failure and returns it (with the node id), so a broken
    /// provider is reported instead of leaving nodes silently unembedded.
    pub async fn backfill_embeddings(
        &self,
        backend: &EmbeddingBackend,
        batch_size: usize,
    ) -> Result<usize, MemoryError> {
        if !backend.is_enabled() {
            return Ok(0);
        }
        let model = backend.model_name();
        let mut embedded = 0usize;
        loop {
            let missing = self.nodes_missing_embeddings(model, batch_size.max(1))?;
            if missing.is_empty() {
                return Ok(embedded);
            }
            for (node_id, text) in missing {
                let vec = backend
                    .embed(&text)
                    .await
                    .map_err(|e| {
                        MemoryError::Embedder(format!(
                            "backfill stopped at node {node_id} after {embedded} embedded: {e}"
                        ))
                    })?
                    .ok_or_else(|| {
                        MemoryError::Embedder(format!("node {node_id} has no embeddable text"))
                    })?;
                self.upsert_embedding(&node_id, model, &vec)?;
                embedded += 1;
            }
        }
    }

    /// Read the rolling plain-text `recent_context.md` auto-profile from `vault_dir` (PrivateOnly).
    pub fn read_recent_context(&self) -> Option<String> {
        let vd = self.vault_dir.as_ref()?;
        let path = vd.join("recent_context.md");
        let raw = std::fs::read_to_string(path).ok()?;
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    }

    /// Append a concise 1-line note to `vault_dir/recent_context.md`, keeping the latest `max_entries`.
    pub fn append_recent_context(&self, note: &str, max_entries: usize) -> Result<(), MemoryError> {
        let Some(vd) = &self.vault_dir else {
            return Ok(());
        };
        let clean = note.trim().replace('\n', " ");
        if clean.is_empty() {
            return Ok(());
        }
        let path = vd.join("recent_context.md");
        let mut lines: Vec<String> = std::fs::read_to_string(&path)
            .unwrap_or_default()
            .lines()
            .map(str::trim)
            .filter(|l| l.starts_with("- "))
            .map(String::from)
            .collect();
        let ts = Utc::now().format("%Y-%m-%d");
        let bullet = format!("- [{ts}] {clean}");
        if lines.last().map(String::as_str) != Some(bullet.as_str()) {
            lines.push(bullet);
        }
        let cap = max_entries.clamp(3, 50);
        if lines.len() > cap {
            lines = lines.split_off(lines.len() - cap);
        }
        let content = format!(
            "# Rolling Recent Context (Auto-Maintained)\n\n{}\n",
            lines.join("\n")
        );
        std::fs::write(path, content)?;
        Ok(())
    }

    /// Index an entire `appledore/wiki/` directory cleanly (idempotent upsert + edge rebuild).
    /// `resolve_vis` maps `(top_level_dir, explicit_frontmatter_visibility)` -> `Visibility`.
    pub fn index_appledore_wiki<F>(
        &self,
        appledore_root: &Path,
        resolve_vis: F,
    ) -> Result<usize, MemoryError>
    where
        F: Fn(Option<&str>, Option<&str>) -> Visibility,
    {
        let wiki_root = appledore_root.join("wiki");
        if !wiki_root.exists() {
            return Ok(0);
        }

        let mut files = Vec::new();
        collect_md_files(&wiki_root, &mut files);
        let now_str = Utc::now().to_rfc3339();
        let mut count = 0usize;
        let mut present_slugs: HashSet<String> = HashSet::new();

        for path in files {
            let Ok(rel) = path.strip_prefix(&wiki_root) else {
                continue;
            };
            let rel_str = rel.to_string_lossy().to_string();
            let slug = normalize_link_key(&rel_str);
            // Count the page as present even if this read fails, so a transient I/O error
            // never prunes it.
            present_slugs.insert(slug.clone());
            let top_dir = rel.components().next().and_then(|c| c.as_os_str().to_str());
            let Ok(raw) = std::fs::read_to_string(&path) else {
                continue;
            };
            let (fm, body) = parse_frontmatter(&raw);
            let title = fm.title.unwrap_or_else(|| {
                path.file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("untitled")
                    .to_string()
            });
            let visibility = resolve_vis(top_dir, fm.visibility.as_deref());
            let memory_type = fm
                .memory_type
                .as_deref()
                .and_then(MemoryType::from_str_loose)
                .unwrap_or_else(|| MemoryType::from_wiki_dir(top_dir.unwrap_or("")));

            let mut links = extract_wikilinks(body);
            for r in &fm.related {
                for l in extract_wikilinks(r) {
                    if !links.contains(&l) {
                        links.push(l);
                    }
                }
            }

            let summary = build_summary(body, 260);
            let source = format!("appledore:{rel_str}");

            self.upsert_node_internal(
                slug,
                title,
                body.to_string(),
                summary,
                memory_type,
                visibility,
                DEFAULT_SCOPE.to_string(),
                source,
                fm.tags,
                links,
                &now_str,
                &now_str,
                None,
                None,
                None,
            )?;
            count += 1;
        }

        self.prune_deleted_source_prefix("appledore", &present_slugs)?;
        self.rebuild_edges()?;
        Ok(count)
    }

    pub fn index_markdown_dir(
        &self,
        source_prefix: &str,
        root: &Path,
        scope: &str,
        default_visibility: Visibility,
    ) -> Result<IndexReport, MemoryError> {
        let prefix = normalize_link_key(source_prefix);
        if prefix.is_empty() {
            return Err(MemoryError::BadRequest(
                "source_prefix cannot be empty".into(),
            ));
        }
        if !root.exists() {
            return Ok(IndexReport {
                indexed: 0,
                pruned: 0,
            });
        }

        let normalized_scope = normalize_scope(scope);
        let mut files = Vec::new();
        collect_md_files(root, &mut files);
        let now_str = Utc::now().to_rfc3339();
        let mut indexed = 0usize;
        let mut present_slugs: HashSet<String> = HashSet::new();

        for path in files {
            let Ok(rel) = path.strip_prefix(root) else {
                continue;
            };
            let rel_str = rel.to_string_lossy().to_string();
            let rel_slug = normalize_link_key(&rel_str);
            let slug = format!("{prefix}/{rel_slug}");
            present_slugs.insert(slug.clone());
            let top_dir = rel.components().next().and_then(|c| c.as_os_str().to_str());
            let Ok(raw) = std::fs::read_to_string(&path) else {
                continue;
            };
            let (fm, body) = parse_frontmatter(&raw);
            if body.trim().is_empty() {
                continue;
            }
            let title = fm.title.unwrap_or_else(|| {
                path.file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("untitled")
                    .to_string()
            });
            let visibility = fm
                .visibility
                .as_deref()
                .and_then(Visibility::from_str_loose)
                .map(|v| v.min(default_visibility))
                .unwrap_or(default_visibility);
            let memory_type = fm
                .memory_type
                .as_deref()
                .and_then(MemoryType::from_str_loose)
                .unwrap_or_else(|| MemoryType::from_wiki_dir(top_dir.unwrap_or("")));

            let mut links = extract_wikilinks(body);
            for r in &fm.related {
                for l in extract_wikilinks(r) {
                    if !links.contains(&l) {
                        links.push(l);
                    }
                }
            }

            let summary = fm
                .description
                .clone()
                .filter(|d| !d.trim().is_empty())
                .unwrap_or_else(|| build_summary(body, 260));
            let source = format!("{prefix}:{rel_str}");

            self.upsert_node_internal(
                slug,
                title,
                body.to_string(),
                summary,
                memory_type,
                visibility,
                normalized_scope.clone(),
                source,
                fm.tags,
                links,
                &now_str,
                &now_str,
                None,
                None,
                None,
            )?;
            indexed += 1;
        }

        let pruned = self.prune_deleted_source_prefix(&prefix, &present_slugs)?;
        self.rebuild_edges()?;
        Ok(IndexReport { indexed, pruned })
    }

    fn prune_deleted_source_prefix(
        &self,
        source_prefix: &str,
        present_slugs: &HashSet<String>,
    ) -> Result<usize, MemoryError> {
        let conn = self.conn.lock().expect("memory db lock poisoned");
        let pattern = format!("{source_prefix}:%");
        let stale: Vec<String> = {
            let mut stmt =
                conn.prepare("SELECT id, slug FROM memory_nodes WHERE source LIKE ?1")?;
            let rows = stmt.query_map(params![pattern], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })?;
            let mut stale = Vec::new();
            for row in rows {
                let (id, slug) = row?;
                if !present_slugs.contains(&slug) {
                    stale.push(id);
                }
            }
            stale
        };
        for id in &stale {
            conn.execute("DELETE FROM memory_fts WHERE node_id = ?1", params![id])?;
            conn.execute("DELETE FROM memory_nodes WHERE id = ?1", params![id])?;
        }
        Ok(stale.len())
    }

    #[allow(clippy::too_many_arguments)]
    fn upsert_node_internal(
        &self,
        slug: String,
        title: String,
        body: String,
        summary: String,
        memory_type: MemoryType,
        visibility: Visibility,
        scope: String,
        source: String,
        tags: Vec<String>,
        links: Vec<String>,
        now_str: &str,
        valid_from_str: &str,
        embedding: Option<(&str, &[f32])>,
        enforce_max_scope: Option<Visibility>,
        enforce_scope: Option<&str>,
    ) -> Result<MemoryRecord, MemoryError> {
        let tags_json = serde_json::to_string(&tags)?;
        let links_json = serde_json::to_string(&links)?;
        let tags_text = tags.join(" ");
        let conn = self.conn.lock().expect("memory db lock poisoned");

        type ExistingRow = (String, String, String, String, String, i64, String, String);
        let existing: Option<ExistingRow> = conn
            .query_row(
                "SELECT id, created_at, title, body, summary, visibility, scope, source FROM memory_nodes WHERE slug = ?1",
                params![slug],
                |r| {
                    Ok((
                        r.get(0)?,
                        r.get(1)?,
                        r.get(2)?,
                        r.get(3)?,
                        r.get(4)?,
                        r.get(5)?,
                        r.get(6)?,
                        r.get(7)?,
                    ))
                },
            )
            .optional()?;

        let (id, created_at) = match existing {
            Some((eid, c, old_title, old_body, old_summary, old_vis, old_scope, old_source)) => {
                if let Some(max_scope) = enforce_max_scope
                    && (old_vis > max_scope as i64 || old_source.starts_with("appledore:"))
                {
                    return Err(MemoryError::BadRequest(format!(
                        "cannot overwrite protected or higher-visibility slug '{slug}'; omit slug to create a new memory"
                    )));
                }
                if let Some(req_scope) = enforce_scope
                    && old_scope != normalize_scope(req_scope)
                {
                    return Err(MemoryError::BadRequest(format!(
                        "cannot overwrite slug '{slug}' owned by another scope"
                    )));
                }
                if old_title != title || old_body != body || old_summary != summary {
                    conn.execute(
                        "DELETE FROM memory_embeddings WHERE node_id = ?1",
                        params![eid],
                    )?;
                }
                conn.execute(
                    r#"UPDATE memory_nodes
                       SET title = ?2, body = ?3, summary = ?4, memory_type = ?5, visibility = ?6,
                           scope = ?7, source = ?8, tags_json = ?9, links_json = ?10, reinforced_at = ?11, superseded_by = NULL
                       WHERE id = ?1"#,
                    params![
                        eid,
                        title,
                        body,
                        summary,
                        memory_type.as_str(),
                        visibility as i64,
                        scope,
                        source,
                        tags_json,
                        links_json,
                        now_str
                    ],
                )?;
                conn.execute("DELETE FROM memory_fts WHERE node_id = ?1", params![eid])?;
                (eid, c)
            }
            None => {
                let nid = Uuid::new_v4().to_string();
                conn.execute(
                    r#"INSERT INTO memory_nodes (
                        id, slug, title, body, summary, memory_type, visibility, scope, source,
                        tags_json, links_json, valid_from, superseded_by, reinforced_at, created_at
                       ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, NULL, ?13, ?13)"#,
                    params![
                        nid,
                        slug,
                        title,
                        body,
                        summary,
                        memory_type.as_str(),
                        visibility as i64,
                        scope,
                        source,
                        tags_json,
                        links_json,
                        valid_from_str,
                        now_str
                    ],
                )?;
                (nid, now_str.to_string())
            }
        };

        conn.execute(
            "INSERT INTO memory_fts (node_id, title, summary, body, tags) VALUES (?1, ?2, ?3, ?4, ?5)",
            params![id, title, summary, body, tags_text],
        )?;

        if let Some((model, vec)) = embedding {
            let blob = encode_f32_le(vec);
            conn.execute(
                "INSERT OR REPLACE INTO memory_embeddings (node_id, model, dims, vec_blob) VALUES (?1, ?2, ?3, ?4)",
                params![id, model, vec.len() as i64, blob],
            )?;
        }

        Ok(MemoryRecord {
            id,
            slug,
            title,
            body,
            summary,
            memory_type,
            visibility,
            scope,
            source,
            tags,
            links,
            valid_from: valid_from_str.to_string(),
            superseded_by: None,
            reinforced_at: now_str.to_string(),
            created_at,
        })
    }

    fn append_plain_text_log(
        &self,
        rec: &MemoryRecord,
        now: chrono::DateTime<Utc>,
    ) -> Result<(), MemoryError> {
        let Some(vd) = &self.vault_dir else {
            return Ok(());
        };
        let ts = now.format("%Y-%m-%d %H:%M UTC");
        let entry = format!(
            "- [{ts}] ({mtype}, {vis}) **{title}**: {summary}\n",
            mtype = rec.memory_type.as_str(),
            vis = rec.visibility.as_str(),
            title = rec.title,
            summary = rec.summary,
        );
        for target in [
            vd.join("buffer.md"),
            vd.join("archive")
                .join(format!("{}.md", now.format("%Y-%m-%d"))),
        ] {
            let mut f = OpenOptions::new().create(true).append(true).open(target)?;
            f.write_all(entry.as_bytes())?;
        }
        Ok(())
    }

    pub fn rebuild_edges(&self) -> Result<usize, MemoryError> {
        let conn = self.conn.lock().expect("memory db lock poisoned");
        let mut lookup: HashMap<String, String> = HashMap::new();
        let mut node_links: Vec<(String, Vec<String>)> = Vec::new();
        let mut curated_anchors: HashMap<String, Vec<String>> = HashMap::new();
        let mut transcript_anchors: Vec<(String, Vec<String>)> = Vec::new();

        {
            struct NodeRow {
                id: String,
                slug: String,
                title: String,
                body: String,
                source: String,
                links: Vec<String>,
            }
            let mut stmt = conn.prepare(
                "SELECT id, slug, title, body, source, links_json FROM memory_nodes WHERE superseded_by IS NULL",
            )?;
            let rows = stmt.query_map([], |r| {
                let links_str: String = r.get(5)?;
                Ok(NodeRow {
                    id: r.get(0)?,
                    slug: r.get(1)?,
                    title: r.get(2)?,
                    body: r.get(3)?,
                    source: r.get(4)?,
                    links: serde_json::from_str(&links_str).unwrap_or_default(),
                })
            })?;

            for row in rows {
                let nr = row?;
                lookup.insert(nr.slug.clone(), nr.id.clone());
                if let Some(stem) = nr.slug.rsplit('/').next() {
                    lookup.insert(stem.to_string(), nr.id.clone());
                }
                lookup.insert(normalize_link_key(&nr.title), nr.id.clone());
                let anchors = extract_entity_anchors(&format!("{} {}", nr.title, nr.body));
                if !anchors.is_empty() {
                    if nr.source.starts_with("transcript:") {
                        transcript_anchors.push((nr.id.clone(), anchors));
                    } else {
                        for a in anchors {
                            curated_anchors.entry(a).or_default().push(nr.id.clone());
                        }
                    }
                }
                node_links.push((nr.id, nr.links));
            }
        }

        conn.execute_batch("BEGIN IMMEDIATE")?;
        let rebuild_res: Result<usize, MemoryError> = (|| {
            conn.execute("DELETE FROM memory_edges", [])?;
            let mut count = 0usize;
            let mut inserted: HashSet<(String, String)> = HashSet::new();
            let mut ins_stmt = conn.prepare(
                "INSERT OR IGNORE INTO memory_edges (src_id, dst_id, weight) VALUES (?1, ?2, 1.0)",
            )?;
            for (src_id, links) in node_links {
                for target in links {
                    if let Some(dst_id) = lookup.get(&target)
                        && dst_id != &src_id
                        && inserted.insert((src_id.clone(), dst_id.clone()))
                    {
                        ins_stmt.execute(params![src_id, dst_id])?;
                        count += 1;
                    }
                }
            }
            for (src_id, anchors) in transcript_anchors {
                for anchor in anchors {
                    if let Some(curated_ids) = curated_anchors.get(&anchor) {
                        for dst_id in curated_ids.iter().take(5) {
                            if dst_id != &src_id
                                && inserted.insert((src_id.clone(), dst_id.clone()))
                            {
                                ins_stmt.execute(params![src_id, dst_id])?;
                                count += 1;
                            }
                        }
                    }
                }
            }
            Ok(count)
        })();
        match rebuild_res {
            Ok(c) => {
                conn.execute_batch("COMMIT")?;
                Ok(c)
            }
            Err(e) => {
                let _ = conn.execute_batch("ROLLBACK");
                Err(e)
            }
        }
    }

    // -----------------------------------------------------------------------
    // Read path: visibility-first hybrid recall + 2-hop spreading activation
    // -----------------------------------------------------------------------

    pub fn recall(
        &self,
        query: &str,
        channel_scope: Visibility,
        limit: usize,
        include_body: bool,
        query_embedding: Option<(&str, &[f32])>,
    ) -> Result<RecallResult, MemoryError> {
        self.recall_in_scopes(
            query,
            channel_scope,
            &[],
            limit,
            include_body,
            query_embedding,
        )
    }

    pub fn recall_in_scopes(
        &self,
        query: &str,
        channel_scope: Visibility,
        allowed_scopes: &[&str],
        limit: usize,
        include_body: bool,
        query_embedding: Option<(&str, &[f32])>,
    ) -> Result<RecallResult, MemoryError> {
        let fts_query = build_fts_query(query);
        let id_query = build_identifier_query(query);
        if fts_query.is_empty() && id_query.is_empty() {
            return Err(MemoryError::BadRequest(
                "recall query has no searchable terms: add a topic, name or identifier (common words such as \"lets do it\" are ignored)".into(),
            ));
        }

        let conn = self.conn.lock().expect("memory db lock poisoned");
        let now = Utc::now();
        let max_vis = channel_scope as i64;
        let scopes = normalize_scope_list(allowed_scopes);

        let filtered_out_count: usize = if fts_query.is_empty() {
            0
        } else if scopes.is_empty() {
            conn.query_row(
                r#"SELECT COUNT(*)
                   FROM memory_fts f
                   JOIN memory_nodes n ON n.id = f.node_id
                   WHERE memory_fts MATCH ?1
                     AND n.superseded_by IS NULL
                     AND n.visibility > ?2"#,
                params![fts_query, max_vis],
                |r| r.get::<_, i64>(0),
            )? as usize
        } else {
            let ph = scope_placeholders(3, scopes.len());
            let sql = format!(
                r#"SELECT COUNT(*)
                   FROM memory_fts f
                   JOIN memory_nodes n ON n.id = f.node_id
                   WHERE memory_fts MATCH ?1
                     AND n.superseded_by IS NULL
                     AND (n.visibility > ?2 OR n.scope NOT IN ({ph}))"#
            );
            let mut bind = vec![SqlValue::from(fts_query.clone()), SqlValue::from(max_vis)];
            for s in &scopes {
                bind.push(SqlValue::from(s.clone()));
            }
            conn.query_row(&sql, params_from_iter(bind), |r| r.get::<_, i64>(0))? as usize
        };

        const RRF_K: f64 = 20.0;
        let mut direct_scores: HashMap<String, f64> = HashMap::new();
        let mut id_matches: HashSet<String> = HashSet::new();
        let channels = [
            (fts_query, 30usize, 1.0f64, false),
            (id_query, 10, 2.0, true),
        ];
        for (match_expr, cap, weight, is_id) in channels {
            if match_expr.is_empty() {
                continue;
            }
            for (rank_idx, row) in fts_ranked(&conn, &match_expr, max_vis, &scopes, cap)?
                .into_iter()
                .enumerate()
            {
                let mtype = MemoryType::from_str_loose(&row.mtype).unwrap_or(MemoryType::Semantic);
                let fresh = freshness_multiplier(&row.reinforced_at, mtype.max_age_days(), now);
                let auth = authority_multiplier(&row.source);
                let recency = recency_multiplier(&row.valid_from, now);
                let rrf = 1000.0 / (RRF_K + (rank_idx + 1) as f64);
                if is_id {
                    id_matches.insert(row.id.clone());
                }
                *direct_scores.entry(row.id).or_insert(0.0) +=
                    weight * rrf * fresh * auth * recency;
            }
        }

        let mut used_embeddings = false;
        let mut sims: HashMap<String, f64> = HashMap::new();
        if let Some((model, qvec)) = query_embedding {
            struct EmbedCandidate {
                id: String,
                sim: f64,
                mtype: String,
                reinforced_at: String,
                source: String,
                valid_from: String,
            }
            let mut sql = String::from(
                r#"SELECT e.node_id, e.vec_blob, n.memory_type, n.reinforced_at, n.source, n.valid_from
                   FROM memory_embeddings e
                   JOIN memory_nodes n ON n.id = e.node_id
                   WHERE n.superseded_by IS NULL AND n.visibility <= ?1 AND e.model = ?2"#,
            );
            let mut bind = vec![SqlValue::from(max_vis), SqlValue::from(model.to_string())];
            if !scopes.is_empty() {
                let ph = scope_placeholders(3, scopes.len());
                sql.push_str(&format!(" AND n.scope IN ({ph})"));
                for s in &scopes {
                    bind.push(SqlValue::from(s.clone()));
                }
            }
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt.query_map(params_from_iter(bind), |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, Vec<u8>>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                    r.get::<_, String>(5)?,
                ))
            })?;
            let mut candidates: Vec<EmbedCandidate> = Vec::new();
            for r in rows {
                let (id, blob, mtype, reinforced_at, source, valid_from) = r?;
                used_embeddings = true;
                let vec = decode_f32_le(&blob);
                let sim = cosine_similarity(qvec, &vec);
                sims.insert(id.clone(), sim);
                if sim >= 0.55 {
                    candidates.push(EmbedCandidate {
                        id,
                        sim,
                        mtype,
                        reinforced_at,
                        source,
                        valid_from,
                    });
                }
            }
            candidates.sort_by(|a, b| {
                b.sim
                    .partial_cmp(&a.sim)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            candidates.truncate(30);
            for (rank_idx, cand) in candidates.into_iter().enumerate() {
                let mtype = MemoryType::from_str_loose(&cand.mtype).unwrap_or(MemoryType::Semantic);
                let fresh = freshness_multiplier(&cand.reinforced_at, mtype.max_age_days(), now);
                let auth = authority_multiplier(&cand.source);
                let recency = recency_multiplier(&cand.valid_from, now);
                let rrf = 1000.0 / (RRF_K + (rank_idx + 1) as f64);
                *direct_scores.entry(cand.id).or_insert(0.0) += rrf * fresh * auth * recency;
            }
        }

        let mut adjacency: HashMap<String, Vec<String>> = HashMap::new();
        if !direct_scores.is_empty() {
            let mut sql = String::from(
                r#"SELECT e.src_id, e.dst_id
                   FROM memory_edges e
                   JOIN memory_nodes s ON s.id = e.src_id
                   JOIN memory_nodes d ON d.id = e.dst_id
                   WHERE s.superseded_by IS NULL AND d.superseded_by IS NULL
                     AND s.visibility <= ?1 AND d.visibility <= ?1"#,
            );
            let mut bind = vec![SqlValue::from(max_vis)];
            if !scopes.is_empty() {
                let ph1 = scope_placeholders(2, scopes.len());
                let ph2 = scope_placeholders(2 + scopes.len(), scopes.len());
                sql.push_str(&format!(" AND s.scope IN ({ph1}) AND d.scope IN ({ph2})"));
                for s in &scopes {
                    bind.push(SqlValue::from(s.clone()));
                }
                for s in &scopes {
                    bind.push(SqlValue::from(s.clone()));
                }
            }
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt.query_map(params_from_iter(bind), |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })?;
            for r in rows {
                let (src, dst) = r?;
                adjacency.entry(src.clone()).or_default().push(dst.clone());
                adjacency.entry(dst).or_default().push(src);
            }
        }

        let spread = spread_activation(&direct_scores, &adjacency, 0.35, 0.25);

        let mut ranked: Vec<(String, f64, u8)> = spread
            .into_iter()
            .map(|(id, (sc, hop))| (id, sc, hop))
            .collect();
        ranked.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| a.0.cmp(&b.0))
        });
        ranked.truncate(limit.clamp(1, 25));

        let mut hits = Vec::new();
        for (id, score, via_hop) in ranked {
            let mut sql = String::from(
                r#"SELECT slug, title, summary, body, memory_type, visibility, scope, source
                   FROM memory_nodes WHERE id = ?1 AND visibility <= ?2"#,
            );
            let mut bind = vec![SqlValue::from(id.clone()), SqlValue::from(max_vis)];
            if !scopes.is_empty() {
                let ph = scope_placeholders(3, scopes.len());
                sql.push_str(&format!(" AND scope IN ({ph})"));
                for s in &scopes {
                    bind.push(SqlValue::from(s.clone()));
                }
            }
            struct RecallRow {
                slug: String,
                title: String,
                summary: String,
                body: String,
                mtype: String,
                vis: i64,
                scope: String,
                source: String,
            }
            let row: Option<RecallRow> = conn
                .query_row(&sql, params_from_iter(bind), |r| {
                    Ok(RecallRow {
                        slug: r.get(0)?,
                        title: r.get(1)?,
                        summary: r.get(2)?,
                        body: r.get(3)?,
                        mtype: r.get(4)?,
                        vis: r.get(5)?,
                        scope: r.get(6)?,
                        source: r.get(7)?,
                    })
                })
                .optional()?;

            if let Some(RecallRow {
                slug,
                title,
                summary,
                body,
                mtype: mtype_s,
                vis: vis_i,
                scope,
                source,
            }) = row
            {
                let vis = match vis_i {
                    0 => Visibility::PublicSafe,
                    1 => Visibility::WorkSafe,
                    _ => Visibility::PrivateOnly,
                };
                let snippet = extract_query_passage(&body, query, 260).unwrap_or(summary);
                let sim = sims.get(&id).map(|s| (s * 1000.0).round() / 1000.0);
                let id_match = id_matches.contains(&id);
                hits.push(RecallHit {
                    id,
                    slug,
                    title,
                    memory_type: MemoryType::from_str_loose(&mtype_s)
                        .unwrap_or(MemoryType::Semantic),
                    visibility: vis,
                    scope,
                    source,
                    score: (score * 1000.0).round() / 1000.0,
                    via_hop,
                    sim,
                    id_match,
                    snippet,
                    body: if include_body { Some(body) } else { None },
                });
            }
        }

        Ok(RecallResult {
            query: query.into(),
            channel_scope,
            filtered_out_count,
            used_embeddings,
            hits,
        })
    }

    // -----------------------------------------------------------------------
    // ADR-003: Structured Attachment Summary Store
    // -----------------------------------------------------------------------

    pub fn save_attachment_summary(
        &self,
        file_path: String,
        mime_type: String,
        summary: String,
        extracted_facts: Vec<String>,
        visibility: Visibility,
    ) -> Result<AttachmentSummary, MemoryError> {
        let id = Uuid::new_v4().to_string();
        let now = Utc::now().to_rfc3339();
        let facts_json = serde_json::to_string(&extracted_facts)?;
        let conn = self.conn.lock().expect("memory db lock poisoned");
        conn.execute(
            r#"INSERT INTO attachment_summaries (id, file_path, mime_type, summary, extracted_facts_json, visibility, created_at)
               VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)"#,
            params![
                id,
                file_path,
                mime_type,
                summary,
                facts_json,
                visibility as i64,
                now
            ],
        )?;
        Ok(AttachmentSummary {
            id,
            file_path,
            mime_type,
            summary,
            extracted_facts,
            visibility,
            created_at: now,
        })
    }

    pub fn get_attachment_summary(
        &self,
        id_or_path: &str,
        channel_scope: Visibility,
    ) -> Result<AttachmentSummary, MemoryError> {
        let conn = self.conn.lock().expect("memory db lock poisoned");
        let rec: Option<AttachmentSummary> = conn
            .query_row(
                r#"SELECT id, file_path, mime_type, summary, extracted_facts_json, visibility, created_at
                   FROM attachment_summaries
                   WHERE (id = ?1 OR file_path = ?1) AND visibility <= ?2
                   ORDER BY created_at DESC LIMIT 1"#,
                params![id_or_path, channel_scope as i64],
                |r| {
                    let f_str: String = r.get(4)?;
                    let vis_i: i64 = r.get(5)?;
                    let vis = match vis_i {
                        0 => Visibility::PublicSafe,
                        1 => Visibility::WorkSafe,
                        _ => Visibility::PrivateOnly,
                    };
                    Ok(AttachmentSummary {
                        id: r.get(0)?,
                        file_path: r.get(1)?,
                        mime_type: r.get(2)?,
                        summary: r.get(3)?,
                        extracted_facts: serde_json::from_str(&f_str).unwrap_or_default(),
                        visibility: vis,
                        created_at: r.get(6)?,
                    })
                },
            )
            .optional()?;
        rec.ok_or_else(|| MemoryError::NotFound(format!("attachment summary '{id_or_path}'")))
    }

    pub fn stats(&self) -> Result<MemoryStats, MemoryError> {
        let conn = self.conn.lock().expect("memory db lock poisoned");
        let total_active: usize = conn.query_row(
            "SELECT COUNT(*) FROM memory_nodes WHERE superseded_by IS NULL",
            [],
            |r| r.get::<_, i64>(0),
        )? as usize;
        let total_superseded: usize = conn.query_row(
            "SELECT COUNT(*) FROM memory_nodes WHERE superseded_by IS NOT NULL",
            [],
            |r| r.get::<_, i64>(0),
        )? as usize;
        let total_edges: usize = conn.query_row("SELECT COUNT(*) FROM memory_edges", [], |r| {
            r.get::<_, i64>(0)
        })? as usize;
        let total_embeddings: usize =
            conn.query_row("SELECT COUNT(*) FROM memory_embeddings", [], |r| {
                r.get::<_, i64>(0)
            })? as usize;
        let total_attachments: usize =
            conn.query_row("SELECT COUNT(*) FROM attachment_summaries", [], |r| {
                r.get::<_, i64>(0)
            })? as usize;

        let mut by_type = HashMap::new();
        {
            let mut stmt = conn.prepare(
                "SELECT memory_type, COUNT(*) FROM memory_nodes WHERE superseded_by IS NULL GROUP BY memory_type",
            )?;
            let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?)))?;
            for r in rows {
                let (k, c) = r?;
                by_type.insert(k, c as usize);
            }
        }

        let mut by_visibility = HashMap::new();
        {
            let mut stmt = conn.prepare(
                "SELECT visibility, COUNT(*) FROM memory_nodes WHERE superseded_by IS NULL GROUP BY visibility",
            )?;
            let rows = stmt.query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?)))?;
            for r in rows {
                let (v, c) = r?;
                let label = match v {
                    0 => "public_safe",
                    1 => "work_safe",
                    _ => "private_only",
                };
                by_visibility.insert(label.to_string(), c as usize);
            }
        }

        let mut by_scope = HashMap::new();
        {
            let mut stmt = conn.prepare(
                "SELECT scope, COUNT(*) FROM memory_nodes WHERE superseded_by IS NULL GROUP BY scope",
            )?;
            let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?)))?;
            for r in rows {
                let (k, c) = r?;
                by_scope.insert(k, c as usize);
            }
        }

        Ok(MemoryStats {
            total_active,
            total_superseded,
            total_edges,
            total_embeddings,
            total_attachments,
            by_type,
            by_visibility,
            by_scope,
        })
    }

    pub fn get_watermark(
        &self,
        source_path: &str,
    ) -> Result<Option<IngestionWatermark>, MemoryError> {
        let conn = self.conn.lock().expect("memory db lock poisoned");
        let rec = conn
            .query_row(
                r#"SELECT source_path, harness, last_line, last_mtime_secs, scope, updated_at
                   FROM ingestion_watermarks WHERE source_path = ?1"#,
                params![source_path],
                |r| {
                    Ok(IngestionWatermark {
                        source_path: r.get(0)?,
                        harness: r.get(1)?,
                        last_line: r.get::<_, i64>(2)? as usize,
                        last_mtime_secs: r.get(3)?,
                        scope: r.get(4)?,
                        updated_at: r.get(5)?,
                    })
                },
            )
            .optional()?;
        Ok(rec)
    }

    pub fn upsert_watermark(&self, wm: &IngestionWatermark) -> Result<(), MemoryError> {
        let conn = self.conn.lock().expect("memory db lock poisoned");
        conn.execute(
            r#"INSERT OR REPLACE INTO ingestion_watermarks
               (source_path, harness, last_line, last_mtime_secs, scope, updated_at)
               VALUES (?1, ?2, ?3, ?4, ?5, ?6)"#,
            params![
                wm.source_path,
                wm.harness,
                wm.last_line as i64,
                wm.last_mtime_secs,
                normalize_scope(&wm.scope),
                wm.updated_at,
            ],
        )?;
        Ok(())
    }

    pub fn queue_procedure(
        &self,
        input: QueueProcedureInput,
    ) -> Result<PendingProcedure, MemoryError> {
        if input.title.trim().is_empty() || input.body.trim().is_empty() {
            return Err(MemoryError::BadRequest(
                "procedure title and body cannot be empty".into(),
            ));
        }
        let id = Uuid::new_v4().to_string();
        let now = Utc::now().to_rfc3339();
        let scope = normalize_scope(&input.scope);
        let tags_json = serde_json::to_string(&input.tags)?;
        let conn = self.conn.lock().expect("memory db lock poisoned");
        conn.execute(
            r#"INSERT INTO pending_procedures (
                id, title, body, scope, visibility, source, tags_json,
                supersedes_slug, rationale, status, created_at, decided_at
               ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, 'pending', ?10, NULL)"#,
            params![
                id,
                input.title,
                input.body,
                scope,
                input.visibility as i64,
                input.source,
                tags_json,
                input.supersedes_slug,
                input.rationale,
                now,
            ],
        )?;
        Ok(PendingProcedure {
            id,
            title: input.title,
            body: input.body,
            scope,
            visibility: input.visibility,
            source: input.source,
            tags: input.tags,
            supersedes_slug: input.supersedes_slug,
            rationale: input.rationale,
            status: "pending".into(),
            created_at: now,
            decided_at: None,
        })
    }

    pub fn list_pending_procedures(
        &self,
        max_visibility: Visibility,
        allowed_scopes: &[&str],
        status: Option<&str>,
        limit: usize,
    ) -> Result<Vec<PendingProcedure>, MemoryError> {
        let conn = self.conn.lock().expect("memory db lock poisoned");
        let scopes = normalize_scope_list(allowed_scopes);
        let mut sql = String::from(
            r#"SELECT id, title, body, scope, visibility, source, tags_json,
                      supersedes_slug, rationale, status, created_at, decided_at
               FROM pending_procedures WHERE visibility <= ?1"#,
        );
        let mut bind: Vec<SqlValue> = vec![SqlValue::from(max_visibility as i64)];
        if let Some(st) = status {
            bind.push(SqlValue::from(st.to_string()));
            sql.push_str(&format!(" AND status = ?{}", bind.len()));
        }
        if !scopes.is_empty() {
            let offset = bind.len() + 1;
            let ph = scope_placeholders(offset, scopes.len());
            sql.push_str(&format!(" AND scope IN ({ph})"));
            for s in &scopes {
                bind.push(SqlValue::from(s.clone()));
            }
        }
        bind.push(SqlValue::from(limit.clamp(1, 200) as i64));
        sql.push_str(&format!(" ORDER BY created_at DESC LIMIT ?{}", bind.len()));

        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(params_from_iter(bind), |r| {
            let tags_s: String = r.get(6)?;
            let vis_i: i64 = r.get(4)?;
            let visibility = match vis_i {
                0 => Visibility::PublicSafe,
                1 => Visibility::WorkSafe,
                _ => Visibility::PrivateOnly,
            };
            Ok(PendingProcedure {
                id: r.get(0)?,
                title: r.get(1)?,
                body: r.get(2)?,
                scope: r.get(3)?,
                visibility,
                source: r.get(5)?,
                tags: serde_json::from_str(&tags_s).unwrap_or_default(),
                supersedes_slug: r.get(7)?,
                rationale: r.get(8)?,
                status: r.get(9)?,
                created_at: r.get(10)?,
                decided_at: r.get(11)?,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    pub fn approve_procedure(
        &self,
        id: &str,
        max_visibility: Visibility,
        allowed_scopes: &[&str],
        embedding: Option<(&str, &[f32])>,
    ) -> Result<(PendingProcedure, MemoryRecord), MemoryError> {
        let mut proc_item = self.load_pending_procedure(id, allowed_scopes)?;
        if proc_item.status != "pending" {
            return Err(MemoryError::BadRequest(format!(
                "procedure '{id}' is already {}",
                proc_item.status
            )));
        }
        if proc_item.visibility > max_visibility {
            return Err(MemoryError::NotFound(format!("pending procedure '{id}'")));
        }

        let input = RememberInput {
            title: proc_item.title.clone(),
            body: proc_item.body.clone(),
            memory_type: MemoryType::Procedural,
            visibility: proc_item.visibility,
            source: proc_item.source.clone(),
            scope: Some(proc_item.scope.clone()),
            tags: proc_item.tags.clone(),
            links: vec![],
            slug: None,
            valid_from: None,
        };

        let rec = if let Some(target) = proc_item.supersedes_slug.as_deref() {
            match self.supersede_in_scopes(
                target,
                max_visibility,
                allowed_scopes,
                &proc_item.scope,
                input.clone(),
                embedding,
            ) {
                Ok((_, rec)) => rec,
                Err(MemoryError::NotFound(_)) => {
                    self.remember_in_scope(max_visibility, &proc_item.scope, input, embedding)?
                }
                Err(e) => return Err(e),
            }
        } else {
            self.remember_in_scope(max_visibility, &proc_item.scope, input, embedding)?
        };

        let now = Utc::now().to_rfc3339();
        {
            let conn = self.conn.lock().expect("memory db lock poisoned");
            conn.execute(
                "UPDATE pending_procedures SET status = 'approved', decided_at = ?2 WHERE id = ?1",
                params![id, now],
            )?;
        }
        proc_item.status = "approved".into();
        proc_item.decided_at = Some(now);
        Ok((proc_item, rec))
    }

    pub fn keep_procedure(
        &self,
        id: &str,
        max_visibility: Visibility,
        allowed_scopes: &[&str],
        embedding: Option<(&str, &[f32])>,
    ) -> Result<(PendingProcedure, MemoryRecord), MemoryError> {
        let mut proc_item = self.load_pending_procedure(id, allowed_scopes)?;
        if proc_item.status != "pending" {
            return Err(MemoryError::BadRequest(format!(
                "procedure '{id}' is already {}",
                proc_item.status
            )));
        }
        if proc_item.visibility > max_visibility {
            return Err(MemoryError::NotFound(format!("pending procedure '{id}'")));
        }

        let input = RememberInput {
            title: proc_item.title.clone(),
            body: proc_item.body.clone(),
            memory_type: MemoryType::Semantic,
            visibility: proc_item.visibility,
            source: proc_item.source.clone(),
            scope: Some(proc_item.scope.clone()),
            tags: proc_item.tags.clone(),
            links: vec![],
            slug: None,
            valid_from: None,
        };
        let rec = self.remember_in_scope(max_visibility, &proc_item.scope, input, embedding)?;

        let now = Utc::now().to_rfc3339();
        {
            let conn = self.conn.lock().expect("memory db lock poisoned");
            conn.execute(
                "UPDATE pending_procedures SET status = 'kept', decided_at = ?2 WHERE id = ?1",
                params![id, now],
            )?;
        }
        proc_item.status = "kept".into();
        proc_item.decided_at = Some(now);
        Ok((proc_item, rec))
    }

    pub fn reject_procedure(
        &self,
        id: &str,
        allowed_scopes: &[&str],
    ) -> Result<PendingProcedure, MemoryError> {
        let mut proc_item = self.load_pending_procedure(id, allowed_scopes)?;
        if proc_item.status != "pending" {
            return Err(MemoryError::BadRequest(format!(
                "procedure '{id}' is already {}",
                proc_item.status
            )));
        }
        let now = Utc::now().to_rfc3339();
        {
            let conn = self.conn.lock().expect("memory db lock poisoned");
            conn.execute(
                "UPDATE pending_procedures SET status = 'rejected', decided_at = ?2 WHERE id = ?1",
                params![id, now],
            )?;
        }
        proc_item.status = "rejected".into();
        proc_item.decided_at = Some(now);
        Ok(proc_item)
    }

    pub fn reject_all_pending_procedures(
        &self,
        allowed_scopes: &[&str],
    ) -> Result<usize, MemoryError> {
        let now = Utc::now().to_rfc3339();
        let scopes = normalize_scope_list(allowed_scopes);
        let conn = self.conn.lock().expect("memory db lock poisoned");
        let changed = if scopes.is_empty() {
            conn.execute(
                "UPDATE pending_procedures SET status = 'rejected', decided_at = ?1 WHERE status = 'pending'",
                params![now],
            )?
        } else {
            let ph = scope_placeholders(2, scopes.len());
            let sql = format!(
                "UPDATE pending_procedures SET status = 'rejected', decided_at = ?1 WHERE status = 'pending' AND scope IN ({ph})"
            );
            let mut bind = vec![SqlValue::from(now)];
            for s in &scopes {
                bind.push(SqlValue::from(s.clone()));
            }
            conn.execute(&sql, params_from_iter(bind))?
        };
        Ok(changed)
    }

    fn load_pending_procedure(
        &self,
        id: &str,
        allowed_scopes: &[&str],
    ) -> Result<PendingProcedure, MemoryError> {
        let conn = self.conn.lock().expect("memory db lock poisoned");
        let scopes = normalize_scope_list(allowed_scopes);
        let mut sql = String::from(
            r#"SELECT id, title, body, scope, visibility, source, tags_json,
                      supersedes_slug, rationale, status, created_at, decided_at
               FROM pending_procedures WHERE id = ?1"#,
        );
        let mut bind = vec![SqlValue::from(id.to_string())];
        if !scopes.is_empty() {
            let ph = scope_placeholders(2, scopes.len());
            sql.push_str(&format!(" AND scope IN ({ph})"));
            for s in &scopes {
                bind.push(SqlValue::from(s.clone()));
            }
        }
        conn.query_row(&sql, params_from_iter(bind), |r| {
            let tags_s: String = r.get(6)?;
            let vis_i: i64 = r.get(4)?;
            let visibility = match vis_i {
                0 => Visibility::PublicSafe,
                1 => Visibility::WorkSafe,
                _ => Visibility::PrivateOnly,
            };
            Ok(PendingProcedure {
                id: r.get(0)?,
                title: r.get(1)?,
                body: r.get(2)?,
                scope: r.get(3)?,
                visibility,
                source: r.get(5)?,
                tags: serde_json::from_str(&tags_s).unwrap_or_default(),
                supersedes_slug: r.get(7)?,
                rationale: r.get(8)?,
                status: r.get(9)?,
                created_at: r.get(10)?,
                decided_at: r.get(11)?,
            })
        })
        .optional()?
        .ok_or_else(|| MemoryError::NotFound(format!("pending procedure '{id}'")))
    }

    pub fn reinforce_node(&self, id: &str) -> Result<(), MemoryError> {
        let now_str = Utc::now().to_rfc3339();
        let conn = self.conn.lock().expect("memory db lock poisoned");
        conn.execute(
            "UPDATE memory_nodes SET reinforced_at = ?2 WHERE id = ?1",
            params![id, now_str],
        )?;
        Ok(())
    }

    pub fn find_nearest_active(
        &self,
        scope: &str,
        model: &str,
        query_vec: &[f32],
        min_sim: f64,
    ) -> Result<Option<(String, String, f64)>, MemoryError> {
        let norm_scope = normalize_scope(scope);
        let conn = self.conn.lock().expect("memory db lock poisoned");
        let mut stmt = conn.prepare(
            r#"SELECT n.id, n.slug, e.vec_blob
               FROM memory_embeddings e
               JOIN memory_nodes n ON n.id = e.node_id
               WHERE n.superseded_by IS NULL AND n.scope = ?1 AND e.model = ?2"#,
        )?;
        let rows = stmt.query_map(params![norm_scope, model], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, Vec<u8>>(2)?,
            ))
        })?;
        let mut best: Option<(String, String, f64)> = None;
        for row in rows {
            let (id, slug, blob) = row?;
            let vec = decode_f32_le(&blob);
            let sim = cosine_similarity(query_vec, &vec);
            if sim >= min_sim && best.as_ref().is_none_or(|b| sim > b.2) {
                best = Some((id, slug, sim));
            }
        }
        Ok(best)
    }

    pub fn dedup_memories(
        &self,
        model: &str,
        min_sim: f64,
        dry_run: bool,
    ) -> Result<DedupReport, MemoryError> {
        struct DedupCandidate {
            id: String,
            title_key: String,
            scope: String,
            source: String,
            created_at: String,
            body_len: usize,
            vec: Option<Vec<f32>>,
        }

        let mut by_scope_rows: HashMap<String, Vec<DedupCandidate>> = HashMap::new();
        {
            let conn = self.conn.lock().expect("memory db lock poisoned");
            let mut stmt = conn.prepare(
                r#"SELECT n.id, n.title, n.scope, n.source, n.created_at, LENGTH(n.body), e.vec_blob
                   FROM memory_nodes n
                   LEFT JOIN memory_embeddings e ON e.node_id = n.id AND e.model = ?1
                   WHERE n.superseded_by IS NULL"#,
            )?;
            let rows = stmt.query_map(params![model], |r| {
                let blob: Option<Vec<u8>> = r.get(6)?;
                let title: String = r.get(1)?;
                Ok(DedupCandidate {
                    id: r.get(0)?,
                    title_key: normalize_link_key(&title),
                    scope: r.get(2)?,
                    source: r.get(3)?,
                    created_at: r.get(4)?,
                    body_len: r.get::<_, i64>(5)? as usize,
                    vec: blob.map(|b| decode_f32_le(&b)),
                })
            })?;
            for row in rows {
                let cand = row?;
                by_scope_rows
                    .entry(cand.scope.clone())
                    .or_default()
                    .push(cand);
            }
        }

        let mut report = DedupReport {
            scopes_scanned: by_scope_rows.len(),
            ..DedupReport::default()
        };
        let mut to_supersede: Vec<(String, String)> = Vec::new();

        for (scope, mut candidates) in by_scope_rows {
            report.active_scanned += candidates.len();
            candidates.sort_by(|a, b| {
                let a_curated = !a.source.starts_with("transcript:");
                let b_curated = !b.source.starts_with("transcript:");
                b_curated
                    .cmp(&a_curated)
                    .then_with(|| b.created_at.cmp(&a.created_at))
                    .then_with(|| b.body_len.cmp(&a.body_len))
                    .then_with(|| a.id.cmp(&b.id))
            });

            let mut kept: Vec<DedupCandidate> = Vec::new();
            let mut scope_dups = 0usize;

            for cand in candidates {
                if !cand.source.starts_with("transcript:") {
                    kept.push(cand);
                    continue;
                }
                let mut dup_of: Option<String> = None;
                for keeper in &kept {
                    let same_title =
                        !cand.title_key.is_empty() && cand.title_key == keeper.title_key;
                    let sim_match = match (&cand.vec, &keeper.vec) {
                        (Some(cv), Some(kv)) => cosine_similarity(cv, kv) >= min_sim,
                        _ => false,
                    };
                    if same_title || sim_match {
                        dup_of = Some(keeper.id.clone());
                        break;
                    }
                }
                if let Some(keeper_id) = dup_of {
                    to_supersede.push((cand.id, keeper_id));
                    scope_dups += 1;
                } else {
                    kept.push(cand);
                }
            }

            if scope_dups > 0 {
                report.by_scope.insert(scope, scope_dups);
                report.superseded_duplicates += scope_dups;
            }
        }

        if !dry_run && !to_supersede.is_empty() {
            {
                let conn = self.conn.lock().expect("memory db lock poisoned");
                conn.execute_batch("BEGIN IMMEDIATE")?;
                let res: Result<(), MemoryError> = (|| {
                    let mut upd =
                        conn.prepare("UPDATE memory_nodes SET superseded_by = ?2 WHERE id = ?1")?;
                    let mut del_fts = conn.prepare("DELETE FROM memory_fts WHERE node_id = ?1")?;
                    for (dup_id, keeper_id) in &to_supersede {
                        upd.execute(params![dup_id, keeper_id])?;
                        del_fts.execute(params![dup_id])?;
                    }
                    Ok(())
                })();
                match res {
                    Ok(()) => conn.execute_batch("COMMIT")?,
                    Err(e) => {
                        let _ = conn.execute_batch("ROLLBACK");
                        return Err(e);
                    }
                }
            }
            self.rebuild_edges()?;
        }

        Ok(report)
    }

    pub fn mark_superseded(
        &self,
        old_id: &str,
        superseded_by_id: &str,
    ) -> Result<bool, MemoryError> {
        let conn = self.conn.lock().expect("memory db lock poisoned");
        let updated = conn.execute(
            "UPDATE memory_nodes SET superseded_by = ?2 WHERE id = ?1 AND superseded_by IS NULL",
            params![old_id, superseded_by_id],
        )?;
        if updated > 0 {
            conn.execute("DELETE FROM memory_fts WHERE node_id = ?1", params![old_id])?;
        }
        Ok(updated > 0)
    }

    pub fn find_contradiction_candidates(
        &self,
        model: &str,
        min_sim: f64,
        max_sim: f64,
        limit: usize,
    ) -> Result<Vec<ContradictionCandidate>, MemoryError> {
        struct EmbeddedNode {
            id: String,
            slug: String,
            title: String,
            body: String,
            vec: Vec<f32>,
        }

        let (curated, transcripts) = {
            let conn = self.conn.lock().expect("memory db lock poisoned");
            let mut stmt = conn.prepare(
                r#"SELECT n.id, n.slug, n.title, n.body, n.source, e.vec_blob
                   FROM memory_nodes n
                   JOIN memory_embeddings e ON e.node_id = n.id AND e.model = ?1
                   WHERE n.superseded_by IS NULL"#,
            )?;
            let rows = stmt.query_map(params![model], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                    r.get::<_, Vec<u8>>(5)?,
                ))
            })?;
            let mut curated = Vec::new();
            let mut transcripts = Vec::new();
            for row in rows {
                let (id, slug, title, body, source, blob) = row?;
                let node = EmbeddedNode {
                    id,
                    slug,
                    title,
                    body,
                    vec: decode_f32_le(&blob),
                };
                if source.starts_with("transcript:") {
                    transcripts.push(node);
                } else {
                    curated.push(node);
                }
            }
            (curated, transcripts)
        };

        let mut pairs = Vec::new();
        for tr in &transcripts {
            let mut best: Option<(&EmbeddedNode, f64)> = None;
            for cur in &curated {
                let sim = cosine_similarity(&tr.vec, &cur.vec);
                if sim >= min_sim && sim <= max_sim && best.as_ref().is_none_or(|b| sim > b.1) {
                    best = Some((cur, sim));
                }
            }
            if let Some((cur, sim)) = best {
                pairs.push(ContradictionCandidate {
                    curated_id: cur.id.clone(),
                    curated_slug: cur.slug.clone(),
                    curated_title: cur.title.clone(),
                    curated_body: cur.body.chars().take(800).collect(),
                    transcript_id: tr.id.clone(),
                    transcript_slug: tr.slug.clone(),
                    transcript_title: tr.title.clone(),
                    transcript_body: tr.body.chars().take(800).collect(),
                    similarity: (sim * 1000.0).round() / 1000.0,
                });
            }
        }

        pairs.sort_by(|a, b| {
            b.similarity
                .partial_cmp(&a.similarity)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        pairs.truncate(limit.clamp(1, 500));
        Ok(pairs)
    }
}

fn authority_multiplier(source: &str) -> f64 {
    if source.starts_with("transcript:") {
        1.0
    } else {
        1.8
    }
}

fn recency_multiplier(valid_from: &str, now: chrono::DateTime<Utc>) -> f64 {
    let Ok(dt) = chrono::DateTime::parse_from_rfc3339(valid_from) else {
        return 1.0;
    };
    let age_days = (now
        .signed_duration_since(dt.with_timezone(&Utc))
        .num_seconds() as f64
        / 86_400.0)
        .max(0.0);
    1.0 + 0.15 / (1.0 + age_days / 30.0)
}

fn extract_query_passage(body: &str, query: &str, max_chars: usize) -> Option<String> {
    let terms: Vec<String> = query
        .split(|c: char| !c.is_alphanumeric() && c != '-' && c != '_')
        .map(|t| t.trim().to_ascii_lowercase())
        .filter(|t| t.len() >= 3)
        .filter(|t| {
            !matches!(
                t.as_str(),
                "the"
                    | "and"
                    | "for"
                    | "with"
                    | "about"
                    | "what"
                    | "from"
                    | "that"
                    | "this"
                    | "how"
            )
        })
        .collect();
    if terms.is_empty() {
        return None;
    }

    let lines: Vec<&str> = body
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .collect();
    if lines.is_empty() {
        return None;
    }

    let mut best_idx = None;
    let mut best_hits = 0usize;
    for (idx, line) in lines.iter().enumerate() {
        let lower = line.to_ascii_lowercase();
        let hits = terms.iter().filter(|t| lower.contains(t.as_str())).count();
        if hits > best_hits {
            best_hits = hits;
            best_idx = Some(idx);
        }
    }

    let start = best_idx?;
    let mut out = String::new();
    for line in &lines[start..] {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(line);
        if out.chars().count() >= max_chars {
            break;
        }
    }
    Some(out.chars().take(max_chars).collect())
}

fn normalize_scope_list(scopes: &[&str]) -> Vec<String> {
    let mut out = Vec::new();
    for s in scopes {
        let norm = normalize_scope(s);
        if !out.contains(&norm) {
            out.push(norm);
        }
    }
    out
}

fn scope_placeholders(offset: usize, count: usize) -> String {
    (0..count)
        .map(|i| format!("?{}", offset + i))
        .collect::<Vec<_>>()
        .join(", ")
}

// ---------------------------------------------------------------------------
// Helpers: FTS query sanitizer, frontmatter parser, wiki walker
// ---------------------------------------------------------------------------

const QUERY_STOPWORDS: &[&str] = &[
    "about", "after", "again", "all", "also", "am", "an", "and", "any", "are", "as", "at", "be",
    "been", "before", "but", "by", "can", "could", "did", "do", "does", "doing", "done", "for",
    "from", "get", "got", "had", "has", "have", "here", "how", "if", "in", "into", "is", "it",
    "its", "just", "lets", "let", "like", "me", "more", "my", "need", "no", "not", "now", "of",
    "ok", "okay", "on", "one", "only", "or", "other", "our", "out", "please", "properly", "so",
    "some", "such", "than", "that", "the", "their", "them", "then", "there", "these", "they",
    "this", "those", "to", "up", "us", "was", "we", "were", "what", "when", "where", "which",
    "while", "who", "why", "will", "with", "would", "yes", "you", "your",
];

fn is_query_stopword(token: &str) -> bool {
    QUERY_STOPWORDS.contains(&token)
}

pub fn query_content_terms(raw: &str) -> Vec<String> {
    raw.split(|c: char| !c.is_alphanumeric() && c != '-')
        .map(|t| t.trim().trim_matches('-').to_ascii_lowercase())
        .filter(|t| t.len() >= 2 && !is_query_stopword(t))
        .collect()
}

fn build_fts_query(raw: &str) -> String {
    query_content_terms(raw)
        .into_iter()
        .map(|t| format!("\"{}\"", t.replace('"', "")))
        .collect::<Vec<_>>()
        .join(" OR ")
}

fn extract_identifiers(raw: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let separators = |c: char| {
        c.is_whitespace()
            || matches!(
                c,
                ',' | '/'
                    | '#'
                    | '('
                    | ')'
                    | '['
                    | ']'
                    | '<'
                    | '>'
                    | '`'
                    | '"'
                    | '\''
                    | '?'
                    | '&'
                    | '='
            )
    };
    for token in raw.split(separators) {
        let t = token
            .trim_matches(|c: char| !c.is_alphanumeric())
            .to_ascii_lowercase();
        if t.is_empty() {
            continue;
        }
        let is_email = t.contains('@') && t.contains('.');
        let is_hex =
            t.starts_with("0x") && t.len() >= 10 && t[2..].chars().all(|c| c.is_ascii_hexdigit());
        let is_ticket = t.split_once('-').is_some_and(|(k, n)| {
            (2..=8).contains(&k.len())
                && k.chars().all(|c| c.is_ascii_alphabetic())
                && n.len() >= 2
                && n.chars().all(|c| c.is_ascii_digit())
        });
        let is_number = t.len() >= 4
            && t.chars().all(|c| c.is_ascii_digit())
            && !(t.len() == 4 && (t.starts_with("19") || t.starts_with("20")));
        if (is_email || is_hex || is_ticket || is_number) && !out.contains(&t) {
            out.push(t);
        }
    }
    out
}

fn build_identifier_query(raw: &str) -> String {
    extract_identifiers(raw)
        .into_iter()
        .map(|t| format!("\"{}\"", t.replace('"', "")))
        .collect::<Vec<_>>()
        .join(" OR ")
}

struct FtsRow {
    id: String,
    mtype: String,
    reinforced_at: String,
    source: String,
    valid_from: String,
}

fn fts_ranked(
    conn: &Connection,
    match_expr: &str,
    max_vis: i64,
    scopes: &[String],
    cap: usize,
) -> Result<Vec<FtsRow>, MemoryError> {
    let mut sql = String::from(
        r#"SELECT n.id, n.memory_type, n.reinforced_at, n.source, n.valid_from, bm25(memory_fts, 0.0, 4.0, 2.0, 1.0, 2.5) AS rank
           FROM memory_fts f
           JOIN memory_nodes n ON n.id = f.node_id
           WHERE memory_fts MATCH ?1
             AND n.superseded_by IS NULL
             AND n.visibility <= ?2"#,
    );
    let mut bind = vec![
        SqlValue::from(match_expr.to_string()),
        SqlValue::from(max_vis),
    ];
    if !scopes.is_empty() {
        let ph = scope_placeholders(3, scopes.len());
        sql.push_str(&format!(" AND n.scope IN ({ph})"));
        for s in scopes {
            bind.push(SqlValue::from(s.clone()));
        }
    }
    sql.push_str(&format!(" ORDER BY rank ASC LIMIT {cap}"));
    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map(params_from_iter(bind), |r| {
        Ok(FtsRow {
            id: r.get(0)?,
            mtype: r.get(1)?,
            reinforced_at: r.get(2)?,
            source: r.get(3)?,
            valid_from: r.get(4)?,
        })
    })?;
    rows.collect::<Result<Vec<_>, _>>()
        .map_err(MemoryError::from)
}

fn embedding_text(title: &str, summary: &str, body: &str) -> String {
    let excerpt: String = body.chars().take(1800).collect();
    if summary.is_empty() || excerpt.starts_with(summary) {
        format!("{title}\n\n{excerpt}")
    } else {
        format!("{title}\n{summary}\n\n{excerpt}")
    }
}

fn build_summary(body: &str, max_chars: usize) -> String {
    let clean: String = body
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .collect::<Vec<_>>()
        .join(" ");
    clean.chars().take(max_chars).collect()
}

#[derive(Default)]
struct Frontmatter {
    title: Option<String>,
    description: Option<String>,
    visibility: Option<String>,
    memory_type: Option<String>,
    tags: Vec<String>,
    related: Vec<String>,
}

fn parse_frontmatter(raw: &str) -> (Frontmatter, &str) {
    let mut fm = Frontmatter::default();
    let rest = if let Some(r) = raw.strip_prefix("---\r\n") {
        r
    } else if let Some(r) = raw.strip_prefix("---\n") {
        r
    } else {
        return (fm, raw);
    };

    // Locate closing `---` line handling both LF and CRLF, including EOF without trailing newline.
    let mut header_end = None;
    let mut body_start = None;
    let mut offset = 0usize;
    for chunk in rest.split_inclusive('\n') {
        let line = chunk.trim_end_matches(['\r', '\n']);
        if line == "---" {
            header_end = Some(offset);
            body_start = Some(offset + chunk.len());
            break;
        }
        offset += chunk.len();
    }
    let (Some(h_end), Some(b_start)) = (header_end, body_start) else {
        return (fm, raw);
    };
    let header = &rest[..h_end];
    let body = &rest[b_start..];

    let mut list_mode: Option<&str> = None;
    for line in header.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("- ") {
            let item = rest.trim().trim_matches('"').trim_matches('\'').to_string();
            match list_mode {
                Some("related") => fm.related.push(item),
                Some("tags") => fm.tags.push(item),
                _ => {}
            }
            continue;
        }
        list_mode = None;
        let Some((k, v)) = line.split_once(':') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim();
        if val.is_empty() {
            if matches!(key, "related" | "tags") {
                list_mode = Some(key);
            }
            continue;
        }
        let unquoted = val.trim_matches('"').trim_matches('\'').to_string();
        match key {
            "title" => fm.title = Some(unquoted),
            "description" => fm.description = Some(unquoted),
            "visibility" => fm.visibility = Some(unquoted),
            "memory_type" | "type" => {
                if key == "memory_type" || fm.memory_type.is_none() {
                    fm.memory_type = Some(unquoted);
                }
            }
            "tags" if val.starts_with('[') => {
                if let Ok(parsed) = serde_json::from_str::<Vec<String>>(val) {
                    fm.tags = parsed;
                }
            }
            _ => {}
        }
    }
    (fm, body)
}

fn collect_md_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with('.')
            || name.starts_with('_')
            || name == "node_modules"
            || name == "target"
        {
            continue;
        }
        if path.is_dir() {
            collect_md_files(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("md")
            && !name.eq_ignore_ascii_case("MEMORY.md")
        {
            out.push(path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn hybrid_recall_enforces_visibility_and_spreads_over_wikilinks() {
        let dir = tempdir().unwrap();
        let engine = MemoryEngine::open_in_memory(Some(dir.path().to_path_buf())).unwrap();

        // Work-safe node A links to Work-safe node B AND Private node C
        engine
            .remember(
                RememberInput {
                    title: "EIP-7702 Delegation".into(),
                    body: "EOA delegation spec referencing [[Account Abstraction]] and [[Private Heart]].".into(),
                    memory_type: MemoryType::Semantic,
                    visibility: Visibility::WorkSafe,
                    source: "appledore:protocols/eip-7702.md".into(),
                    scope: None,
                    tags: vec!["ethereum".into()],
                    links: vec![],
                    slug: Some("protocols/eip-7702".into()),
                    valid_from: None,
                },
                None,
            )
            .unwrap();

        engine
            .remember(
                RememberInput {
                    title: "Account Abstraction".into(),
                    body: "ERC-4337 bundlers and paymasters for smart accounts.".into(),
                    memory_type: MemoryType::Semantic,
                    visibility: Visibility::WorkSafe,
                    source: "appledore:protocols/account-abstraction.md".into(),
                    scope: None,
                    tags: vec!["ethereum".into()],
                    links: vec![],
                    slug: Some("protocols/account-abstraction".into()),
                    valid_from: None,
                },
                None,
            )
            .unwrap();

        engine
            .remember(
                RememberInput {
                    title: "Private Heart".into(),
                    body: "Personal reflection about delegation stress and relationships.".into(),
                    memory_type: MemoryType::Emotional,
                    visibility: Visibility::PrivateOnly,
                    source: "appledore:relationships/private-heart.md".into(),
                    scope: None,
                    tags: vec![],
                    links: vec![],
                    slug: Some("relationships/private-heart".into()),
                    valid_from: None,
                },
                None,
            )
            .unwrap();

        // Work query for "delegation": must return EIP-7702 (hop 0) + Account Abstraction (hop 1),
        // and MUST filter out Private Heart (neither direct nor via 1-hop link!)
        let work = engine
            .recall("delegation", Visibility::WorkSafe, 10, false, None)
            .unwrap();
        assert_eq!(work.filtered_out_count, 1);
        let titles: Vec<&str> = work.hits.iter().map(|h| h.title.as_str()).collect();
        assert!(titles.contains(&"EIP-7702 Delegation"));
        assert!(titles.contains(&"Account Abstraction"));
        assert!(!titles.contains(&"Private Heart"));
        assert_eq!(
            work.hits
                .iter()
                .find(|h| h.title == "Account Abstraction")
                .unwrap()
                .via_hop,
            1
        );

        // Plain-text buffer.md & archive were written
        assert!(dir.path().join("buffer.md").exists());
    }

    #[test]
    fn bitemporal_supersede_hides_stale_fact_from_recall() {
        let engine = MemoryEngine::open_in_memory(None).unwrap();
        let old = engine
            .remember(
                RememberInput {
                    title: "Sprint Demo Schedule".into(),
                    body: "Sprint demo is on Tuesday at 3 PM in Room B.".into(),
                    memory_type: MemoryType::Episodic,
                    visibility: Visibility::WorkSafe,
                    source: "live:telegram".into(),
                    scope: None,
                    tags: vec!["work".into()],
                    links: vec![],
                    slug: Some("live/sprint-demo-v1".into()),
                    valid_from: None,
                },
                None,
            )
            .unwrap();

        let _ = engine
            .supersede(
                &old.id,
                RememberInput {
                    title: "Sprint Demo Schedule".into(),
                    body: "Sprint demo moved to Thursday at 11 AM in Room C.".into(),
                    memory_type: MemoryType::Episodic,
                    visibility: Visibility::WorkSafe,
                    source: "live:telegram".into(),
                    scope: None,
                    tags: vec!["work".into()],
                    links: vec![],
                    slug: Some("live/sprint-demo-v2".into()),
                    valid_from: None,
                },
                None,
            )
            .unwrap();

        let res = engine
            .recall("sprint demo", Visibility::WorkSafe, 5, true, None)
            .unwrap();
        assert_eq!(res.hits.len(), 1);
        assert!(res.hits[0].body.as_deref().unwrap().contains("Thursday"));
        assert_eq!(engine.stats().unwrap().total_superseded, 1);
    }

    #[test]
    fn attachment_summary_respects_visibility_scope() {
        let engine = MemoryEngine::open_in_memory(None).unwrap();
        let att = engine
            .save_attachment_summary(
                "/tmp/itinerary.png".into(),
                "image/png".into(),
                "SFO->NRT->SIN separate tickets".into(),
                vec!["Booking TEST9988".into()],
                Visibility::PrivateOnly,
            )
            .unwrap();

        assert!(
            engine
                .get_attachment_summary(&att.id, Visibility::WorkSafe)
                .is_err()
        );
        let got = engine
            .get_attachment_summary(&att.id, Visibility::PrivateOnly)
            .unwrap();
        assert_eq!(got.extracted_facts, vec!["Booking TEST9988"]);
    }

    #[test]
    fn supersede_scoped_blocks_cross_visibility_overwrite_and_recent_context_rolls() {
        let dir = tempdir().unwrap();
        let engine = MemoryEngine::open_in_memory(Some(dir.path().to_path_buf())).unwrap();
        let priv_node = engine
            .remember(
                RememberInput {
                    title: "Private Travel".into(),
                    body: "Flying to Kyoto on April 14".into(),
                    memory_type: MemoryType::Episodic,
                    visibility: Visibility::PrivateOnly,
                    source: "live:ios_app".into(),
                    scope: None,
                    tags: vec![],
                    links: vec![],
                    slug: Some("live/private-travel".into()),
                    valid_from: None,
                },
                None,
            )
            .unwrap();

        // WorkSafe channel must NOT supersede a PrivateOnly node
        assert!(
            engine
                .supersede_scoped(
                    &priv_node.slug,
                    Visibility::WorkSafe,
                    RememberInput {
                        title: "Hijacked".into(),
                        body: "Overwritten".into(),
                        memory_type: MemoryType::Episodic,
                        visibility: Visibility::WorkSafe,
                        source: "live:work_discord".into(),
                        scope: None,
                        tags: vec![],
                        links: vec![],
                        slug: None,
                        valid_from: None,
                    },
                    None,
                )
                .is_err()
        );

        // PrivateOnly channel CAN supersede it
        let (_old_id, updated) = engine
            .supersede_scoped(
                &priv_node.slug,
                Visibility::PrivateOnly,
                RememberInput {
                    title: "Private Travel".into(),
                    body: "Moved Kyoto trip to May 2".into(),
                    memory_type: MemoryType::Episodic,
                    visibility: Visibility::PrivateOnly,
                    source: "auto_consolidate:ios_app".into(),
                    scope: None,
                    tags: vec![],
                    links: vec![],
                    slug: None,
                    valid_from: None,
                },
                None,
            )
            .unwrap();
        assert!(updated.body.contains("May 2"));

        // Rolling recent_context.md caps entries cleanly
        for i in 1..=5 {
            engine
                .append_recent_context(&format!("Focus item {i}"), 3)
                .unwrap();
        }
        let ctx = engine.read_recent_context().unwrap();
        assert!(!ctx.contains("Focus item 1"));
        assert!(!ctx.contains("Focus item 2"));
        assert!(ctx.contains("Focus item 3"));
        assert!(ctx.contains("Focus item 5"));
    }

    fn live_input(slug: &str, title: &str, body: &str) -> RememberInput {
        RememberInput {
            title: title.into(),
            body: body.into(),
            memory_type: MemoryType::Semantic,
            visibility: Visibility::PrivateOnly,
            source: "live:test".into(),
            scope: None,
            tags: vec![],
            links: vec![],
            slug: Some(slug.into()),
            valid_from: None,
        }
    }

    fn write_wiki_page(root: &Path, rel: &str, body: &str) {
        let path = root.join("wiki").join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, body).unwrap();
    }

    #[test]
    fn supersede_with_same_slug_is_rejected_and_keeps_memory() {
        let engine = MemoryEngine::open_in_memory(None).unwrap();
        engine
            .remember(live_input("live/oolong", "Tea", "Prefers oolong tea"), None)
            .unwrap();

        let err = engine
            .supersede(
                "live/oolong",
                live_input("live/oolong", "Tea", "Prefers green tea"),
                None,
            )
            .unwrap_err();
        assert!(matches!(err, MemoryError::BadRequest(_)));

        let res = engine
            .recall("oolong tea", Visibility::PrivateOnly, 5, true, None)
            .unwrap();
        assert_eq!(res.hits.len(), 1);
        assert!(res.hits[0].body.as_deref().unwrap().contains("oolong"));
        assert_eq!(engine.stats().unwrap().total_superseded, 0);
    }

    #[test]
    fn recall_ignores_vectors_from_a_different_embedding_model() {
        let engine = MemoryEngine::open_in_memory(None).unwrap();
        engine
            .remember(
                live_input(
                    "live/burnout",
                    "Shutdown Loop",
                    "Exhaustion triggers withdrawal",
                ),
                Some(("model-a", &[1.0, 0.0, 0.0])),
            )
            .unwrap();
        let query = [1.0, 0.0, 0.0];

        let same = engine
            .recall(
                "burning out",
                Visibility::PrivateOnly,
                5,
                false,
                Some(("model-a", &query)),
            )
            .unwrap();
        assert_eq!(same.hits.len(), 1);

        let other = engine
            .recall(
                "burning out",
                Visibility::PrivateOnly,
                5,
                false,
                Some(("model-b", &query)),
            )
            .unwrap();
        assert!(other.hits.is_empty());
        assert!(!other.used_embeddings);
    }

    #[test]
    fn reindexing_an_edited_page_drops_its_stale_embedding_only() {
        let dir = tempdir().unwrap();
        write_wiki_page(dir.path(), "tools/rust.md", "Rust ownership notes");
        write_wiki_page(dir.path(), "tools/zig.md", "Zig comptime notes");
        let engine = MemoryEngine::open_in_memory(None).unwrap();
        engine
            .index_appledore_wiki(dir.path(), |_, _| Visibility::WorkSafe)
            .unwrap();
        for (id, _) in engine.nodes_missing_embeddings("m", 10).unwrap() {
            engine.upsert_embedding(&id, "m", &[1.0, 0.0]).unwrap();
        }
        assert!(engine.nodes_missing_embeddings("m", 10).unwrap().is_empty());

        write_wiki_page(dir.path(), "tools/rust.md", "Rust borrow checker notes");
        engine
            .index_appledore_wiki(dir.path(), |_, _| Visibility::WorkSafe)
            .unwrap();

        let missing = engine.nodes_missing_embeddings("m", 10).unwrap();
        assert_eq!(missing.len(), 1);
        assert!(missing[0].1.contains("borrow checker"));
    }

    #[test]
    fn reindex_prunes_deleted_wiki_pages_but_keeps_live_memories() {
        let dir = tempdir().unwrap();
        write_wiki_page(dir.path(), "tools/rust.md", "Rust ownership notes");
        write_wiki_page(dir.path(), "tools/zig.md", "Zig comptime notes");
        let engine = MemoryEngine::open_in_memory(None).unwrap();
        engine
            .index_appledore_wiki(dir.path(), |_, _| Visibility::WorkSafe)
            .unwrap();
        engine
            .remember(
                live_input("live/zig-pref", "Zig", "Wants to learn Zig notes"),
                None,
            )
            .unwrap();

        std::fs::remove_file(dir.path().join("wiki/tools/zig.md")).unwrap();
        engine
            .index_appledore_wiki(dir.path(), |_, _| Visibility::WorkSafe)
            .unwrap();

        let res = engine
            .recall("zig notes", Visibility::PrivateOnly, 10, false, None)
            .unwrap();
        let slugs: Vec<&str> = res.hits.iter().map(|h| h.slug.as_str()).collect();
        assert!(!slugs.contains(&"tools/zig"));
        assert!(slugs.contains(&"live/zig-pref"));
        assert_eq!(engine.stats().unwrap().total_active, 2);
    }

    #[test]
    fn crlf_frontmatter_and_remember_scoped_protect_private_nodes() {
        let dir = tempdir().unwrap();
        let proto_dir = dir.path().join("wiki/protocols");
        std::fs::create_dir_all(&proto_dir).unwrap();
        // Windows CRLF frontmatter inside a work_safe folder with explicit visibility: private_only
        std::fs::write(
            proto_dir.join("crlf-secret.md"),
            "---\r\ntitle: CRLF Secret\r\nvisibility: private_only\r\n---\r\nTop secret CRLF payload.\r\n",
        )
        .unwrap();

        let engine = MemoryEngine::open_in_memory(None).unwrap();
        engine
            .index_appledore_wiki(dir.path(), |_, fm| {
                fm.and_then(Visibility::from_str_loose)
                    .unwrap_or(Visibility::WorkSafe)
            })
            .unwrap();

        let work = engine
            .recall("CRLF payload", Visibility::WorkSafe, 5, false, None)
            .unwrap();
        assert!(work.hits.is_empty());
        assert_eq!(work.filtered_out_count, 1);

        // WorkSafe remember_scoped cannot overwrite a PrivateOnly or appledore: slug
        let err = engine.remember_scoped(
            Visibility::WorkSafe,
            RememberInput {
                title: "Overwrite".into(),
                body: "Bad".into(),
                memory_type: MemoryType::Semantic,
                visibility: Visibility::PublicSafe,
                source: "live:work_discord".into(),
                scope: None,
                tags: vec![],
                links: vec![],
                slug: Some("protocols/crlf-secret".into()),
                valid_from: None,
            },
            None,
        );
        assert!(err.is_err());
    }

    #[test]
    fn named_scopes_isolate_recall_graph_hops_and_writes() {
        let engine = MemoryEngine::open_in_memory(None).unwrap();

        let mut a = live_input(
            "fraud/case-a",
            "Fraud Case A",
            "Card testing cluster referencing [[Secret Bridge]].",
        );
        a.visibility = Visibility::WorkSafe;
        engine
            .remember_in_scope(Visibility::WorkSafe, "fraud-ops", a, None)
            .unwrap();

        let mut bridge = live_input(
            "personal/secret-bridge",
            "Secret Bridge",
            "Links to [[Fraud Hidden]] from personal scope.",
        );
        bridge.visibility = Visibility::WorkSafe;
        engine
            .remember_in_scope(Visibility::WorkSafe, "personal", bridge, None)
            .unwrap();

        let mut hidden = live_input(
            "fraud/hidden",
            "Fraud Hidden",
            "Unrelated keyword target reachable only via personal bridge.",
        );
        hidden.visibility = Visibility::WorkSafe;
        engine
            .remember_in_scope(Visibility::WorkSafe, "fraud-ops", hidden, None)
            .unwrap();

        let res = engine
            .recall_in_scopes(
                "card testing",
                Visibility::PrivateOnly,
                &["fraud-ops"],
                10,
                false,
                None,
            )
            .unwrap();
        let slugs: Vec<&str> = res.hits.iter().map(|h| h.slug.as_str()).collect();
        assert!(slugs.contains(&"fraud/case-a"));
        assert!(!slugs.contains(&"personal/secret-bridge"));
        assert!(!slugs.contains(&"fraud/hidden"));

        let cross_overwrite = engine.remember_in_scope(
            Visibility::PrivateOnly,
            "fraud-ops",
            live_input("personal/secret-bridge", "Hijack", "Attempt overwrite"),
            None,
        );
        assert!(cross_overwrite.is_err());

        let cross_supersede = engine.supersede_in_scopes(
            "personal/secret-bridge",
            Visibility::PrivateOnly,
            &["fraud-ops"],
            "fraud-ops",
            live_input("fraud/new-bridge", "Hijack", "Attempt supersede"),
            None,
        );
        assert!(cross_supersede.is_err());

        let (_old_id, replaced) = engine
            .supersede_in_scopes(
                "fraud/case-a",
                Visibility::WorkSafe,
                &["fraud-ops"],
                "fraud-ops",
                live_input(
                    "fraud/case-a-v2",
                    "Fraud Case A",
                    "Updated card testing cluster.",
                ),
                None,
            )
            .unwrap();
        assert_eq!(replaced.scope, "fraud-ops");
        assert_eq!(engine.stats().unwrap().by_scope.get("fraud-ops"), Some(&2));
    }

    #[test]
    fn index_markdown_dir_indexes_updates_and_prunes_independently() {
        let dir = tempdir().unwrap();
        let fraud_dir = dir.path().join("fraud");
        let docs_dir = dir.path().join("docs");
        std::fs::create_dir_all(&fraud_dir).unwrap();
        std::fs::create_dir_all(&docs_dir).unwrap();

        std::fs::write(
            fraud_dir.join("sardine.md"),
            "---\ntitle: Sardine Rules\ntype: procedural\n---\n\nAlways check shadow mode before enforcing.",
        )
        .unwrap();
        std::fs::write(
            fraud_dir.join("obsolete.md"),
            "Old dispute checklist to be removed.",
        )
        .unwrap();
        std::fs::write(
            docs_dir.join("arch.md"),
            "Architecture overview for cash backend.",
        )
        .unwrap();

        let engine = MemoryEngine::open_in_memory(None).unwrap();
        assert!(
            engine
                .index_markdown_dir("", &fraud_dir, "fraud-ops", Visibility::WorkSafe)
                .is_err()
        );

        let r1 = engine
            .index_markdown_dir("fraud-notes", &fraud_dir, "fraud-ops", Visibility::WorkSafe)
            .unwrap();
        assert_eq!(r1.indexed, 2);
        assert_eq!(r1.pruned, 0);

        let r2 = engine
            .index_markdown_dir("repo-docs", &docs_dir, "cash-be", Visibility::WorkSafe)
            .unwrap();
        assert_eq!(r2.indexed, 1);

        std::fs::remove_file(fraud_dir.join("obsolete.md")).unwrap();
        let r3 = engine
            .index_markdown_dir("fraud-notes", &fraud_dir, "fraud-ops", Visibility::WorkSafe)
            .unwrap();
        assert_eq!(r3.indexed, 1);
        assert_eq!(r3.pruned, 1);

        let fraud_hits = engine
            .recall_in_scopes(
                "shadow mode",
                Visibility::WorkSafe,
                &["fraud-ops"],
                5,
                false,
                None,
            )
            .unwrap();
        assert_eq!(fraud_hits.hits.len(), 1);
        assert_eq!(fraud_hits.hits[0].scope, "fraud-ops");

        let docs_hits = engine
            .recall_in_scopes(
                "architecture cash",
                Visibility::WorkSafe,
                &["cash-be"],
                5,
                false,
                None,
            )
            .unwrap();
        assert_eq!(docs_hits.hits.len(), 1);
        assert_eq!(docs_hits.hits[0].scope, "cash-be");
    }

    #[test]
    fn dedup_and_authority_ranking_prefer_curated_and_collapse_transcript_copies() {
        let engine = MemoryEngine::open_in_memory(None).unwrap();

        let curated = RememberInput {
            title: "Prod DB Access".into(),
            body: "Use proddb IAM reader for production Postgres queries.".into(),
            memory_type: MemoryType::Semantic,
            visibility: Visibility::WorkSafe,
            source: "dotfiles-memories:proddb.md".into(),
            scope: Some("appledore".into()),
            tags: vec![],
            links: vec![],
            slug: Some("dotfiles/proddb".into()),
            valid_from: None,
        };
        engine
            .remember(curated, Some(("m", &[1.0, 0.0, 0.0, 0.0])))
            .unwrap();

        for i in 0..3 {
            let dup = RememberInput {
                title: format!("Prod DB Copy {i}"),
                body: "Use proddb IAM reader for production Postgres queries.".into(),
                memory_type: MemoryType::Semantic,
                visibility: Visibility::WorkSafe,
                source: format!("transcript:claude:s{i}.jsonl"),
                scope: Some("appledore".into()),
                tags: vec![],
                links: vec![],
                slug: Some(format!("live/proddb-dup-{i}")),
                valid_from: None,
            };
            engine
                .remember(dup, Some(("m", &[0.99, 0.05, 0.0, 0.0])))
                .unwrap();
        }

        let res = engine
            .recall_in_scopes(
                "proddb postgres",
                Visibility::WorkSafe,
                &["appledore"],
                5,
                false,
                Some(("m", &[1.0, 0.0, 0.0, 0.0])),
            )
            .unwrap();
        assert_eq!(res.hits[0].slug, "dotfiles/proddb");

        let dry = engine.dedup_memories("m", 0.90, true).unwrap();
        assert_eq!(dry.superseded_duplicates, 3);
        assert_eq!(engine.stats().unwrap().total_active, 4);

        let applied = engine.dedup_memories("m", 0.90, false).unwrap();
        assert_eq!(applied.superseded_duplicates, 3);
        assert_eq!(engine.stats().unwrap().total_active, 1);
        assert_eq!(engine.stats().unwrap().total_superseded, 3);
    }

    #[test]
    fn rrf_passage_snippets_entity_links_and_visibility_filtered_procedures() {
        let engine = MemoryEngine::open_in_memory(None).unwrap();
        engine
            .remember(
                RememberInput {
                    title: "Dispute Queued Until Settlement".into(),
                    body: "Intro line with generic context.\n\nDetails: pending_submission_to_rain means queued until settlement for TXN-10015.".into(),
                    memory_type: MemoryType::Semantic,
                    visibility: Visibility::WorkSafe,
                    source: "dotfiles-memories:dispute.md".into(),
                    scope: Some("global".into()),
                    tags: vec!["dispute".into()],
                    links: vec![],
                    slug: Some("dotfiles/dispute".into()),
                    valid_from: Some("2026-12-01T00:00:00Z".into()),
                },
                Some(("m", &[1.0, 0.0, 0.0, 0.0])),
            )
            .unwrap();
        engine
            .remember(
                RememberInput {
                    title: "Transcript Followup".into(),
                    body: "Investigated TXN-10015 refund ring settlement behavior.".into(),
                    memory_type: MemoryType::Semantic,
                    visibility: Visibility::WorkSafe,
                    source: "transcript:claude:other.jsonl".into(),
                    scope: Some("fraud-ops".into()),
                    tags: vec![],
                    links: vec![],
                    slug: Some("live/txn-10015".into()),
                    valid_from: Some("2026-11-01T00:00:00Z".into()),
                },
                Some(("m", &[0.0, 1.0, 0.0, 0.0])),
            )
            .unwrap();

        assert!(engine.stats().unwrap().total_edges >= 1);

        let res = engine
            .recall(
                "pending_submission_to_rain queued",
                Visibility::WorkSafe,
                5,
                false,
                Some(("m", &[1.0, 0.0, 0.0, 0.0])),
            )
            .unwrap();
        assert_eq!(res.hits[0].slug, "dotfiles/dispute");
        assert!(res.hits[0].snippet.contains("pending_submission_to_rain"));

        engine
            .queue_procedure(QueueProcedureInput {
                title: "Private Rule".into(),
                body: "Secret workflow".into(),
                scope: "global".into(),
                visibility: Visibility::PrivateOnly,
                source: "test".into(),
                tags: vec![],
                supersedes_slug: None,
                rationale: String::new(),
            })
            .unwrap();
        let work_procs = engine
            .list_pending_procedures(Visibility::WorkSafe, &[], Some("pending"), 20)
            .unwrap();
        assert!(work_procs.is_empty());
        let priv_procs = engine
            .list_pending_procedures(Visibility::PrivateOnly, &[], Some("pending"), 20)
            .unwrap();
        assert_eq!(priv_procs.len(), 1);
    }
    #[test]
    fn identifiers_cover_prs_tickets_hex_and_emails_but_not_years_or_dates() {
        let ids = extract_identifiers(
            "review https://github.com/etherfi-protocol/cash-be/pull/11931 for TXN-10120, PR #11844, \
             wallet 0xA64752aBcDeF00, mail Someone@Example.com, in 2026 on 2026-12-08, 400k and 100gb",
        );
        assert_eq!(
            ids,
            vec![
                "11931",
                "txn-10120",
                "11844",
                "0xa64752abcdef00",
                "someone@example.com"
            ]
        );
        assert!(extract_identifiers("lets do it").is_empty());
        assert!(extract_identifiers("0x12 and 123").is_empty());
    }

    #[test]
    fn content_terms_drop_conversational_stopwords() {
        assert!(query_content_terms("can we now do it please").is_empty());
        assert_eq!(
            query_content_terms("lets freeze the cards"),
            vec!["freeze", "cards"]
        );
    }

    #[test]
    fn identifier_match_outranks_term_overlap_and_is_flagged() {
        let engine = MemoryEngine::open_in_memory(None).unwrap();
        let mut inputs = vec![(
            "live/target".to_string(),
            "Note".to_string(),
            "Follow-up for #11844.".to_string(),
        )];
        for i in 0..2 {
            inputs.push((
                format!("live/distractor-{i}"),
                "Refund review guard".to_string(),
                format!("Review the refund guard and spend basis in cash-be, item {i}."),
            ));
        }
        for i in 0..20 {
            inputs.push((
                format!("live/filler-{i}"),
                format!("Filler {i}"),
                format!("Unrelated note number {i} about lunch."),
            ));
        }
        for (slug, title, body) in &inputs {
            engine
                .remember(live_input(slug, title, body), None)
                .unwrap();
        }
        let res = engine
            .recall(
                "review the refund guard spend basis cash-be PR 11844",
                Visibility::PrivateOnly,
                3,
                false,
                None,
            )
            .unwrap();
        assert_eq!(res.hits[0].slug, "live/target");
        assert!(res.hits[0].id_match);
        assert!(res.hits.iter().skip(1).all(|h| !h.id_match));
        assert!(res.hits.iter().all(|h| h.sim.is_none()));
    }

    #[test]
    fn identifier_only_queries_are_accepted() {
        let engine = MemoryEngine::open_in_memory(None).unwrap();
        engine
            .remember(
                live_input("live/t", "Ticket", "Tracked under TXN-10360."),
                None,
            )
            .unwrap();
        let res = engine
            .recall("TXN-10360", Visibility::PrivateOnly, 3, false, None)
            .unwrap();
        assert_eq!(res.hits.len(), 1);
        assert!(res.hits[0].id_match);
    }

    #[test]
    fn recall_reports_cosine_similarity_for_embedded_hits() {
        let engine = MemoryEngine::open_in_memory(None).unwrap();
        let rec = engine
            .remember(live_input("live/v", "Vector", "freeze pacing note"), None)
            .unwrap();
        engine.upsert_embedding(&rec.id, "m", &[1.0, 0.0]).unwrap();
        let res = engine
            .recall(
                "freeze",
                Visibility::PrivateOnly,
                3,
                false,
                Some(("m", &[0.6, 0.8])),
            )
            .unwrap();
        assert_eq!(res.hits[0].sim, Some(0.6));
    }

    #[test]
    fn memory_index_files_are_not_indexed() {
        let dir = tempdir().unwrap();
        std::fs::write(
            dir.path().join("MEMORY.md"),
            "- [Freeze](freeze.md) - pacing",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("freeze.md"),
            "Freeze pacing is 30 writes a minute.",
        )
        .unwrap();
        let engine = MemoryEngine::open_in_memory(None).unwrap();
        let report = engine
            .index_markdown_dir("mem", dir.path(), "global", Visibility::WorkSafe)
            .unwrap();
        assert_eq!(report.indexed, 1);
        let res = engine
            .recall("freeze pacing", Visibility::WorkSafe, 5, false, None)
            .unwrap();
        assert_eq!(
            res.hits.iter().map(|h| h.slug.as_str()).collect::<Vec<_>>(),
            vec!["mem/freeze"]
        );
    }
}
