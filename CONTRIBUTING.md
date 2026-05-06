# Contributing to Cerememory

Thank you for your interest in Cerememory. This project aims to build an open
standard for AI memory, and community contributions are essential to that
mission.

Cerememory is currently a Rust-first, source-distributed project. The standard
operating path is a local `cerememory serve` process plus MCP clients that proxy
to it with `cerememory mcp --server-url ...`. Python/TypeScript SDKs, native
bindings, Docker images, and package-publishing workflows are not part of the
active repository surface.

## How to Contribute

### Reporting Issues

- Use GitHub Issues for bug reports, feature requests, and questions
- Search existing issues before creating a new one
- For bug reports, include: Rust version, OS, command run, configuration,
  steps to reproduce, expected behavior, actual behavior, and any sanitized logs
- For feature requests, explain the use case and how it fits Cerememory's
  local-first, non-agentic memory-database boundary
- Never include API keys, credentials, private journal content, or unredacted
  user data in issue bodies or logs

### Pull Requests

1. Fork the repository
2. Create a feature branch from `main` (`git checkout -b feature/your-feature`)
3. Make your changes
4. Add or update tests for the changed behavior
5. Run the relevant low-CPU targeted test command while iterating
6. Run formatting and lint checks for the touched surface
7. Run the full low-load workspace sweep before opening a PR when the change
   affects shared Rust types, storage, transports, CLI behavior, security, or
   release behavior
8. Submit a pull request against `main`

For release, security, dependency, or cross-workspace changes, also run the
release gate described in [docs/release.md](docs/release.md).

### Commit Messages

Use conventional commits:

```text
feat(store-raw): add raw journal retention policy
fix(mcp): reject unsafe export output path
docs(recorder): clarify spool retry behavior
test(review): cover superseded review queue filtering
refactor(engine): isolate review-state scheduling helpers
```

Prefixes: `feat`, `fix`, `docs`, `test`, `refactor`, `perf`, `ci`, `chore`

## Areas of Contribution

### Rust Core Engine

The core engine is where the most technically demanding work happens. If you
are comfortable with Rust, these areas need attention:

- Store implementations: raw journal, episodic, semantic, procedural,
  emotional, and working memory
- Decay, reconsolidation, review/freshness scheduling, and dream-tick lifecycle
- Spreading activation and cross-store association behavior
- Cross-store index coordination across redb, Tantivy, and vector state
- Security and durability: store encryption, audit log verification, archive
  import/export, and safe failure handling
- Transport bindings: HTTP via axum, gRPC via tonic, and MCP via rmcp
- CLI behavior for stateful operations, migration, audit, review, and archive
  workflows

### MCP and Recorder Workflows

MCP is a proxy to a shared HTTP server. Do not reintroduce an embedded-store MCP
mode that opens the same data directory from multiple processes.

Useful contributions include:

- Improving explicit MCP tools such as `store`, `store_raw`, `batch_store_raw`,
  `recall`, `recall_raw`, `dream_tick`, `review_tick`, `record_review`,
  `review_queue`, `forget`, `inspect`, `stats`, and `export`
- Improving upstream HTTP error handling, timeout behavior, and safe auth
  handling for `cerememory mcp --server-url ...`
- Hardening `cerememory-recorder` capture normalization, redaction, spooling,
  retry behavior, diagnostics, and generated Codex hook helpers
- Keeping the recorder thin: it should normalize observed events and send raw
  journal batches to `/v1/encode/raw/batch`; planning, execution, and memory
  curation remain outside the recorder and core database

### Optional LLM Adapters

The default binary does not include external LLM providers and should continue
to work with `[llm].provider = "none"` and no OpenAI, Anthropic, or Gemini API
key.

Provider integrations live as optional Rust adapters:

- `adapters/adapter-openai`
- `adapters/adapter-claude`
- `adapters/adapter-gemini`

Build provider support explicitly, for example:

```bash
cargo build -p cerememory-cli --release --features llm-openai
```

External LLM E2E tests are opt-in and require intentionally configured provider
secrets. They are not a release gate for the standard no-external-API path.

### Neuroscience and Memory-Model Review

If you have expertise in cognitive neuroscience, memory research, or learning
systems, we especially value:

- Review of the decay mathematical model
- Review of spreading activation and association traversal behavior
- Review of dream-tick summarization and raw-to-curated memory boundaries
- Review of adaptive freshness scheduling in
  [ADR-011](docs/adr/011-adaptive-review-and-freshness.md)
- Suggestions for better modeling of reconsolidation, volatility, freshness,
  and evidence-backed memory maintenance
- Literature references for cross-modal association and memory consolidation

### Documentation and Translation

- Improve documentation clarity
- Add examples, operational notes, and troubleshooting guidance
- Keep repository docs aligned with the source-only distribution model
- Translate documentation (Japanese, Chinese, Korean, Spanish, etc.)

The landing page and documentation site live in a separate repository:
`~/Projects/dev_cerememory/cerememory-docs`.

## Development Setup

### Prerequisites

- Rust 1.95.0 via [rustup](https://rustup.rs/). The workspace is pinned by
  [rust-toolchain.toml](rust-toolchain.toml).
- Cargo, rustfmt, and clippy. The toolchain file installs rustfmt and clippy.
- `protoc` for gRPC protobuf generation.
- For release checks: `cargo-audit`, `cargo-deny`, and `cargo-outdated`.

### Build

```bash
git clone https://github.com/co-r-e/cerememory.git
cd cerememory
cargo build -p cerememory-cli --release
```

Optional recorder companion:

```bash
cargo build -p cerememory-recorder --release
```

Optional provider adapter builds:

```bash
cargo build -p cerememory-cli --release --features llm-openai
cargo build -p cerememory-cli --release --features llm-claude
cargo build -p cerememory-cli --release --features llm-gemini
```

### Run the Standard Local Path

Run exactly one long-lived server for a data directory:

```bash
target/release/cerememory serve --data-dir ~/.cerememory/data
```

Point MCP clients at that server:

```toml
[mcp_servers.cerememory]
command = "/absolute/path/to/target/release/cerememory"
args = ["mcp", "--server-url", "http://127.0.0.1:8420"]
```

If the server requires auth, pass the upstream key through
`CEREMEMORY_SERVER_API_KEY` in the MCP client environment instead of placing
secrets on the command line.

### Test

Use the low-load helpers during local development:

```bash
# Routine development: prefer a targeted suite
scripts/test-rust-cool.sh -p cerememory-engine --lib
scripts/test-rust-cool.sh -p cerememory-integration-tests --test phase3
scripts/test-rust-cool.sh -p cerememory-recorder --test http

# Before opening a broad PR: run the full workspace sweep
scripts/test-rust-workspace-cool.sh
```

The Rust helper scripts default to a single Cargo build job and single-threaded
test execution:

- `CARGO_BUILD_JOBS=1`
- `RUST_TEST_THREADS=1`
- `RAYON_NUM_THREADS=1`

This is intentional. It keeps local test runs CPU-friendly even when they take
longer.

### Format and Lint

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
```

For provider-specific changes, also check the relevant feature set:

```bash
cargo check -p cerememory-cli --no-default-features --features llm-openai --locked
cargo check -p cerememory-cli --no-default-features --features llm-claude --locked
cargo check -p cerememory-cli --no-default-features --features llm-gemini --locked
cargo clippy -p cerememory-cli --all-targets --all-features --locked -- -D warnings
```

### Release Gate

Release candidates and high-risk infrastructure changes should pass:

```bash
scripts/release-check.sh
```

The script requires `rustc 1.95.0`, `protoc`, `cargo-audit`, `cargo-deny`, and
`cargo-outdated`. It checks formatting, CLI feature combinations, clippy,
workspace tests, benchmark compilation, advisories, dependency policy, root
dependency freshness, and whitespace errors.

## Architecture Overview

Before contributing, please read:

1. [Whitepaper](docs/cerememory-whitepaper.pdf): Understand the philosophy and
   neuroscience foundations
2. [CMP Specification](docs/cmp-spec-v1.pdf): Understand the original v1
   protocol snapshot; check current Rust protocol and transport code for newer
   operations
3. [MCP Agent Metadata](docs/mcp-agent-metadata.md): Understand caller-supplied
   MetaMemory in no-external-API MCP workflows
4. [Recorder Companion](docs/recorder.md): Understand Capture Event JSONL,
   redaction, spooling, and hook helper behavior
5. [ADRs](docs/adr/): Understand why specific technology choices were made

The active workspace structure is:

- `cerememory-core`: Shared types, traits, auth helpers, media types, and CMP
  protocol definitions
- `cerememory-config`: TOML and environment configuration
- `cerememory-store-raw`: Preserved raw journal storage and raw recall support
- `cerememory-store-*`: Curated episodic, semantic, procedural, emotional, and
  working store implementations
- `cerememory-decay`: Fidelity decay and noise processing
- `cerememory-association`: Spreading activation engine
- `cerememory-evolution`: Self-tuning memory dynamics
- `cerememory-index`: Cross-store text, vector, and structured indexing
- `cerememory-engine`: Orchestrator for encode, recall, lifecycle, archive,
  review, dream, and introspection operations
- `cerememory-transport-http`: HTTP/REST binding
- `cerememory-transport-grpc`: gRPC binding
- `cerememory-transport-mcp`: MCP stdio proxy binding
- `cerememory-archive`: CMA JSON Lines archive export/import and encryption
- `cerememory-cli`: `cerememory` binary
- `cerememory-recorder`: Companion binary for observed-event capture into the
  raw journal
- `adapters/adapter-*`: Optional experimental Rust LLM adapters
- `tests/integration`: Cross-crate integration tests

## Code Style

- Follow standard Rust conventions and idioms
- Use rustfmt defaults
- Document public APIs with doc comments
- Write unit or integration tests for new behavior
- Prefer explicit error types over `unwrap()` / `expect()` in library code
- Use `thiserror` for error type definitions
- Use `tracing` for logging, not `println!` or `log`
- Do not log secrets, bearer tokens, raw private content, or unredacted Capture
  Event payloads
- Validate external input at transport and CLI boundaries
- Keep user-facing errors sanitized while preserving useful server-side
  diagnostics
- Preserve backward compatibility for serialized records with `serde(default)`
  when adding optional fields

## Communication

- GitHub Issues: Bug reports, feature requests, technical discussions
- Pull Requests: Code contributions

## License

By contributing to Cerememory, you agree that your contributions will be
licensed under the MIT License.

## Code of Conduct

Be respectful, constructive, and welcoming. We are building infrastructure for
human memory; let us treat each other with the care that mission deserves.

---

Thank you for helping build the memory layer that AI has been missing.
