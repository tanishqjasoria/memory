# memory

Standalone hybrid memory engine and scoped MCP server extracted from [`tanishqjasoria/melange`](https://github.com/tanishqjasoria/melange).

## Crates

- `crates/memory` (`melange-memory`) — SQLite (WAL + FTS5 BM25), pluggable embeddings (`OpenAiCompatEmbedder` and optional `local-onnx` via `fastembed`), 2-hop `[[wikilink]]` spreading, typed freshness decay, SQL-enforced visibility ACLs, named domain scopes, and Markdown directory indexing.
- `crates/server` (`memory-server`) — Local HTTP (`/mcp`, `/health`) and stdio MCP server with policy-enforced scope isolation, Markdown vault indexing, and a pluggable `LlmBackend` (`cli` for `claude -p` / `pi`, or `openai_compat` for Venice / OpenAI).

## Quick start

Copy `memory.example.toml` to `memory.toml`, adjust your `[[sources]]` and `[policies.*]`, then:

```bash
# Build with local ONNX embeddings enabled
cargo build --release --features local-onnx

# Index configured Markdown directories
cargo run --features local-onnx -- --config memory.toml index

# Start HTTP MCP server on 127.0.0.1:6789
cargo run --features local-onnx -- --config memory.toml serve

# Or run as a stdio MCP server for a specific policy
cargo run --features local-onnx -- --config memory.toml mcp-stdio --policy default
```

## Development

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all -- --check
```
