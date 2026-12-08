# memory

Standalone hybrid memory engine extracted from [`tanishqjasoria/melange`](https://github.com/tanishqjasoria/melange).

## Crates

- `crates/memory` (`melange-memory`) — SQLite (WAL + FTS5 BM25), pluggable embeddings (`OpenAiCompatEmbedder` and optional `local-onnx` via `fastembed`), 2-hop `[[wikilink]]` spreading, typed freshness decay, and code-enforced visibility ACLs.

## Development

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all -- --check
```
