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

## Prompt hook

`hook-recall` reads a Claude Code `UserPromptSubmit` payload on stdin and prints the memories
to attach. A result is attached when it scores at least `--min-score` and has cosine similarity
of at least `--min-sim`, or when it contains an identifier from the prompt (a PR or ticket
number, an email, or a `0x` address). For a short follow-up such as "lets do it", the hook adds
the previous assistant turn from `transcript_path` to the search.

## Measuring recall

`eval` runs labelled prompts through the same search and gate as the hook. Each line of the
cases file is a JSON object:

```json
{"id": "p1", "kind": "prompt", "prompt": "review PR 11844", "context": "", "relevant": ["live/pr-11844-review"]}
```

`kind` is `prompt` or `rule`; `context` is the previous assistant turn; `relevant` lists the
slugs that would help. Results that are not in `relevant` count as noise, so label new results
before comparing runs. Keep cases files outside this repo when they hold work content.

```bash
memory-server --config memory.toml eval --cases cases.jsonl --min-score 140
memory-server --config memory.toml eval --cases cases.jsonl --min-score 140 --show
memory-server --config memory.toml eval --cases cases.jsonl --sweep
```

The report gives precision (useful share of attached results), coverage (share of prompts with
a relevant memory that got one), prompts that got only noise, and rule cases hit.

## Development

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all -- --check
```
