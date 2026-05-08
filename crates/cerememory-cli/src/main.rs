//! Cerememory CLI — command-line interface for the living memory database.

use std::io::{IsTerminal, Write};
use std::net::{SocketAddr, ToSocketAddrs};
use std::sync::Arc;

use anyhow::{Context, Result};
use clap::{value_parser, Parser, Subcommand};
use tracing_subscriber::EnvFilter;
use uuid::Uuid;

use cerememory_config::ServerConfig;
use cerememory_core::protocol::*;
use cerememory_core::types::*;
use cerememory_engine::CerememoryEngine;

#[derive(Parser)]
#[command(
    name = "cerememory",
    about = "A living memory database for the age of AI",
    version
)]
struct Cli {
    /// Data directory for persistent storage
    #[arg(long, global = true)]
    data_dir: Option<String>,

    /// Path to configuration TOML file
    #[arg(long, global = true)]
    config: Option<String>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RemoteMcpOptions {
    server_url: String,
    server_api_key: Option<String>,
    server_timeout_secs: Option<u64>,
}

#[derive(Subcommand)]
enum Commands {
    /// Start the HTTP server (and optionally a gRPC server)
    Serve {
        /// HTTP port to listen on
        #[arg(long)]
        port: Option<u16>,

        /// gRPC port (disabled if not specified)
        #[arg(long)]
        grpc_port: Option<u16>,
    },

    /// Consolidate episodic memory into semantic memory.
    Consolidate {
        /// Consolidation strategy: incremental, full, or selective.
        #[arg(long, default_value = "incremental")]
        strategy: String,

        /// Minimum record age in hours before consolidation.
        #[arg(long, default_value_t = 0)]
        min_age_hours: u32,

        /// Minimum access count before consolidation.
        #[arg(long, default_value_t = 0)]
        min_access_count: u32,

        /// Preview the work without mutating state.
        #[arg(long)]
        dry_run: bool,
    },

    /// Change the recall mode used by stateful operations.
    SetMode {
        /// Recall mode: human or perfect.
        #[arg(value_parser = parse_recall_mode)]
        mode: RecallMode,

        /// Optional comma-separated store filter.
        #[arg(long)]
        scope: Option<String>,
    },

    /// Store a new memory record
    Store {
        /// Text content to store
        text: String,

        /// Target store (episodic, semantic, procedural, emotional, working)
        #[arg(long, default_value = "episodic")]
        store: String,

        /// Comma-separated embedding vector (e.g., "0.1,0.2,0.3")
        #[arg(long)]
        embedding: Option<String>,

        /// Caller-supplied MetaMemory JSON describing intent, rationale, evidence, and decision context.
        #[arg(long)]
        meta_json: Option<String>,
    },

    /// Store a verbatim raw journal record
    StoreRaw {
        /// Text content to preserve verbatim
        text: String,

        /// Session identifier
        #[arg(long)]
        session_id: String,

        /// Optional topic identifier
        #[arg(long)]
        topic_id: Option<String>,

        /// Raw source: conversation, tool_io, scratchpad, summary, imported
        #[arg(long, default_value = "conversation")]
        source: String,

        /// Speaker: user, assistant, system, tool
        #[arg(long, default_value = "user")]
        speaker: String,

        /// Visibility: normal, private_scratch, sealed
        #[arg(long, default_value = "normal")]
        visibility: String,

        /// Secrecy level: public, sensitive, secret
        #[arg(long, default_value = "public")]
        secrecy_level: String,

        /// Caller-supplied MetaMemory JSON describing why this raw record is being preserved.
        #[arg(long)]
        meta_json: Option<String>,
    },

    /// Recall memories by query
    Recall {
        /// Text query
        query: String,

        /// Maximum results
        #[arg(long, default_value = "10", value_parser = parse_recall_limit)]
        limit: u32,

        /// Recall mode (human or perfect)
        #[arg(long, default_value = "human")]
        mode: String,
    },

    /// Recall raw journal records
    RecallRaw {
        /// Optional text query
        query: Option<String>,

        /// Optional session filter
        #[arg(long)]
        session_id: Option<String>,

        /// Maximum results
        #[arg(long, default_value = "10", value_parser = parse_recall_limit)]
        limit: u32,

        /// Include private scratch
        #[arg(long)]
        include_private_scratch: bool,

        /// Include sealed
        #[arg(long)]
        include_sealed: bool,

        /// Optional comma-separated secrecy filter
        #[arg(long)]
        secrecy_levels: Option<String>,
    },

    /// Inspect a specific record
    Inspect {
        /// Record UUID
        record_id: Uuid,
    },

    /// Show system statistics
    Stats,

    /// Run a decay tick
    DecayTick {
        /// Simulated duration in seconds
        #[arg(long, default_value = "3600")]
        duration: u32,
    },

    /// Run a freshness review tick
    ReviewTick {
        /// Optional comma-separated store filter
        #[arg(long)]
        stores: Option<String>,

        /// Maximum due candidates to return
        #[arg(long, default_value = "10")]
        limit: u32,

        /// Preview due candidates without marking them due
        #[arg(long)]
        dry_run: bool,

        /// Include pinned records
        #[arg(long)]
        include_pinned: bool,
    },

    /// Show the freshness review queue without mutating state
    ReviewQueue {
        /// Optional comma-separated store filter
        #[arg(long)]
        stores: Option<String>,

        /// Maximum candidates to return
        #[arg(long, default_value = "10")]
        limit: u32,

        /// Include pinned records
        #[arg(long)]
        include_pinned: bool,
    },

    /// Record an explicit freshness review outcome for a memory
    RecordReview {
        /// Record UUID
        record_id: Uuid,

        /// Outcome: confirmed, updated, superseded, contradicted, needs_evidence, pinned, unpinned
        outcome: String,

        /// Optional corrected text content when outcome is updated
        #[arg(long)]
        content: Option<String>,

        /// Optional freshness value in [0.0, 1.0]
        #[arg(long)]
        freshness: Option<f64>,

        /// Optional importance value in [0.0, 1.0]
        #[arg(long)]
        importance: Option<f64>,

        /// Optional volatility value in [0.0, 1.0]
        #[arg(long)]
        volatility: Option<f64>,

        /// Optional source confidence value in [0.0, 1.0]
        #[arg(long)]
        source_confidence: Option<f64>,

        /// Optional review reason. Do not include secrets.
        #[arg(long)]
        review_reason: Option<String>,

        /// Optional UUID of a superseding or contradicting record
        #[arg(long)]
        superseded_by: Option<Uuid>,
    },

    /// Run a dream tick
    DreamTick {
        /// Optional session filter
        #[arg(long)]
        session_id: Option<String>,

        /// Preview only
        #[arg(long)]
        dry_run: bool,

        /// Maximum groups
        #[arg(long, default_value = "10")]
        max_groups: u32,

        /// Include private scratch
        #[arg(long)]
        include_private_scratch: bool,

        /// Include sealed
        #[arg(long)]
        include_sealed: bool,

        /// Promote eligible groups into semantic memory
        #[arg(long, default_value_t = true)]
        promote_semantic: bool,

        /// Optional comma-separated secrecy filter
        #[arg(long)]
        secrecy_levels: Option<String>,
    },

    /// Forget (delete) a record
    Forget {
        /// Record UUID to forget
        record_id: Uuid,

        /// Also delete associated records
        #[arg(long)]
        cascade: bool,

        /// Required confirmation flag
        #[arg(long)]
        confirm: bool,
    },

    /// Export all records to a CMA archive file
    Export {
        /// Output file path
        #[arg(long, default_value = "./backup.cma")]
        output: String,

        /// Archive format (cma or jsonl alias).
        #[arg(long, default_value = "cma")]
        format: String,

        /// Comma-separated store filter.
        #[arg(long)]
        stores: Option<String>,

        /// Include raw journal in the exported archive.
        #[arg(long)]
        include_raw_journal: bool,

        /// Encrypt the exported archive.
        #[arg(long)]
        encrypt: bool,

        /// Overwrite the output file if it already exists.
        #[arg(long)]
        overwrite: bool,

        /// Passphrase for archive encryption.
        #[arg(long)]
        encryption_key: Option<String>,

        /// Read the archive encryption passphrase from stdin.
        #[arg(long)]
        encryption_key_stdin: bool,
    },

    /// Health check (for service supervisors / Kubernetes liveness probes)
    Healthcheck {
        /// HTTP port to check (defaults to the configured HTTP port)
        #[arg(long)]
        port: Option<u16>,
    },

    /// Import records from a CMA archive file
    Import {
        /// Path to the CMA archive file
        path: String,

        /// Import strategy: merge or replace.
        #[arg(long, default_value = "merge")]
        strategy: String,

        /// Decryption passphrase for encrypted archives.
        #[arg(long)]
        decryption_key: Option<String>,

        /// Read the archive decryption passphrase from stdin.
        #[arg(long)]
        decryption_key_stdin: bool,

        /// Conflict resolution: keep_existing, keep_imported, keep_newer.
        #[arg(long, default_value = "keep_newer")]
        conflict_resolution: String,
    },

    /// Rewrite existing plaintext persistent redb payloads using configured store encryption.
    MigrateStoreEncryption {
        /// Required confirmation flag for non-interactive use.
        #[arg(long)]
        confirm: bool,
    },

    /// Verify the tamper-evident audit log hash chain.
    AuditVerify {
        /// Audit log path. Defaults to security.audit_log_path or data_dir/audit.jsonl.
        #[arg(long)]
        path: Option<String>,
    },

    /// Start the MCP (Model Context Protocol) server on stdio
    Mcp {
        /// Proxy MCP requests to an existing Cerememory HTTP server instead of opening local storage.
        #[arg(long, required = true)]
        server_url: String,

        /// Bearer token for the upstream Cerememory HTTP server. Falls back to CEREMEMORY_SERVER_API_KEY when omitted.
        #[arg(long)]
        server_api_key: Option<String>,

        /// Optional request timeout for the upstream Cerememory HTTP server in seconds. Omit to disable per-request timeout.
        #[arg(long, value_parser = value_parser!(u64).range(1..))]
        server_timeout_secs: Option<u64>,
    },
}

fn parse_store_type(s: &str) -> Result<StoreType> {
    s.to_lowercase()
        .parse::<StoreType>()
        .map_err(|_| {
            anyhow::anyhow!(
                "Invalid store type '{}'. Valid values: episodic, semantic, procedural, emotional, working",
                s
            )
        })
}

fn parse_embedding(s: &str) -> Result<Vec<f32>> {
    s.split(',')
        .map(|v| v.trim().parse::<f32>().context("Invalid embedding value"))
        .collect()
}

fn parse_meta_memory_json(value: Option<String>) -> Result<Option<MetaMemory>> {
    value
        .filter(|raw| !raw.trim().is_empty())
        .map(|raw| {
            let meta: MetaMemory = serde_json::from_str(&raw).context("Invalid MetaMemory JSON")?;
            meta.validate().context("Invalid MetaMemory payload")?;
            Ok(meta)
        })
        .transpose()
}

fn parse_recall_mode(value: &str) -> Result<RecallMode, String> {
    match value.trim().to_lowercase().as_str() {
        "human" => Ok(RecallMode::Human),
        "perfect" => Ok(RecallMode::Perfect),
        other => Err(format!(
            "Invalid recall mode '{other}'. Valid options: human, perfect"
        )),
    }
}

fn parse_recall_limit(value: &str) -> Result<u32, String> {
    let parsed = value
        .parse::<u32>()
        .map_err(|err| format!("expected a non-negative integer: {err}"))?;
    if parsed == 0 || parsed > MAX_RECALL_LIMIT {
        return Err(format!(
            "limit must be between 1 and {MAX_RECALL_LIMIT}; use a narrower query or page requests"
        ));
    }
    Ok(parsed)
}

fn parse_review_outcome(value: &str) -> Result<ReviewOutcome> {
    match value.trim().to_lowercase().as_str() {
        "confirmed" => Ok(ReviewOutcome::Confirmed),
        "updated" => Ok(ReviewOutcome::Updated),
        "superseded" => Ok(ReviewOutcome::Superseded),
        "contradicted" => Ok(ReviewOutcome::Contradicted),
        "needs_evidence" | "needs-evidence" => Ok(ReviewOutcome::NeedsEvidence),
        "pinned" => Ok(ReviewOutcome::Pinned),
        "unpinned" => Ok(ReviewOutcome::Unpinned),
        other => anyhow::bail!(
            "Invalid review outcome '{}'. Valid values: confirmed, updated, superseded, contradicted, needs_evidence, pinned, unpinned",
            other
        ),
    }
}

fn parse_store_list(value: &str) -> Result<Vec<StoreType>> {
    value
        .split(',')
        .map(|item| {
            item.trim().parse::<StoreType>().map_err(|_| {
                anyhow::anyhow!(
                    "Invalid store type '{}'. Valid values: episodic, semantic, procedural, emotional, working",
                    item.trim()
                )
            })
        })
        .collect()
}

fn parse_consolidation_strategy(value: &str) -> Result<ConsolidationStrategy> {
    match value.trim().to_lowercase().as_str() {
        "incremental" => Ok(ConsolidationStrategy::Incremental),
        "full" => Ok(ConsolidationStrategy::Full),
        "selective" => Ok(ConsolidationStrategy::Selective),
        other => anyhow::bail!(
            "Invalid consolidation strategy '{}'. Valid options: incremental, full, selective",
            other
        ),
    }
}

fn parse_conflict_resolution(value: &str) -> Result<ConflictResolution> {
    match value.trim().to_lowercase().as_str() {
        "keep_existing" => Ok(ConflictResolution::KeepExisting),
        "keep_imported" => Ok(ConflictResolution::KeepImported),
        "keep_newer" => Ok(ConflictResolution::KeepNewer),
        other => anyhow::bail!(
            "Invalid conflict resolution '{}'. Valid options: keep_existing, keep_imported, keep_newer",
            other
        ),
    }
}

fn parse_import_strategy(value: &str) -> Result<ImportStrategy> {
    match value.trim().to_lowercase().as_str() {
        "merge" => Ok(ImportStrategy::Merge),
        "replace" => Ok(ImportStrategy::Replace),
        other => anyhow::bail!(
            "Invalid import strategy '{}'. Valid options: merge, replace",
            other
        ),
    }
}

fn parse_raw_source(value: &str) -> Result<RawSource> {
    match value.trim().to_lowercase().as_str() {
        "conversation" => Ok(RawSource::Conversation),
        "tool_io" => Ok(RawSource::ToolIo),
        "scratchpad" => Ok(RawSource::Scratchpad),
        "summary" => Ok(RawSource::Summary),
        "imported" => Ok(RawSource::Imported),
        other => anyhow::bail!(
            "Invalid raw source '{}'. Valid options: conversation, tool_io, scratchpad, summary, imported",
            other
        ),
    }
}

fn parse_raw_speaker(value: &str) -> Result<RawSpeaker> {
    match value.trim().to_lowercase().as_str() {
        "user" => Ok(RawSpeaker::User),
        "assistant" => Ok(RawSpeaker::Assistant),
        "system" => Ok(RawSpeaker::System),
        "tool" => Ok(RawSpeaker::Tool),
        other => anyhow::bail!(
            "Invalid raw speaker '{}'. Valid options: user, assistant, system, tool",
            other
        ),
    }
}

fn parse_raw_visibility(value: &str) -> Result<RawVisibility> {
    match value.trim().to_lowercase().as_str() {
        "normal" => Ok(RawVisibility::Normal),
        "private_scratch" => Ok(RawVisibility::PrivateScratch),
        "sealed" => Ok(RawVisibility::Sealed),
        other => anyhow::bail!(
            "Invalid raw visibility '{}'. Valid options: normal, private_scratch, sealed",
            other
        ),
    }
}

fn parse_secrecy_level(value: &str) -> Result<SecrecyLevel> {
    match value.trim().to_lowercase().as_str() {
        "public" => Ok(SecrecyLevel::Public),
        "sensitive" => Ok(SecrecyLevel::Sensitive),
        "secret" => Ok(SecrecyLevel::Secret),
        other => anyhow::bail!(
            "Invalid secrecy level '{}'. Valid options: public, sensitive, secret",
            other
        ),
    }
}

fn parse_secrecy_levels(value: &str) -> Result<Vec<SecrecyLevel>> {
    value
        .split(',')
        .map(|item| parse_secrecy_level(item.trim()))
        .collect()
}

fn read_secret_from_stdin(label: &str) -> Result<String> {
    if std::io::stdin().is_terminal() {
        let prompt = format!("{label}: ");
        let secret = rpassword::prompt_password(prompt)?;
        if secret.trim().is_empty() {
            anyhow::bail!("{label} must not be empty");
        }
        return Ok(secret);
    }

    let mut input = String::new();
    std::io::stdin().read_line(&mut input)?;
    // Only strip the trailing newline (matching rpassword::prompt_password behavior)
    let secret = input
        .trim_end_matches('\n')
        .trim_end_matches('\r')
        .to_string();
    if secret.trim().is_empty() {
        anyhow::bail!("{label} must not be empty");
    }
    Ok(secret)
}

fn write_archive_file(path: &str, bytes: &[u8], overwrite: bool) -> Result<()> {
    let mut options = std::fs::OpenOptions::new();
    options.write(true);
    if overwrite {
        options.create(true).truncate(true);
    } else {
        options.create_new(true);
    }

    let mut file = options.open(path).map_err(|err| {
        if !overwrite && err.kind() == std::io::ErrorKind::AlreadyExists {
            anyhow::anyhow!(
                "Refusing to overwrite existing archive file '{path}'. Choose a new --output path or pass --overwrite."
            )
        } else {
            anyhow::anyhow!("Failed to create archive file '{path}': {err}")
        }
    })?;
    file.write_all(bytes)
        .with_context(|| format!("Failed to write archive file '{path}'"))?;
    Ok(())
}

fn bind_address_is_loopback(bind_address: &str) -> bool {
    // Direct IP checks (no DNS resolution needed)
    if bind_address == "localhost" || bind_address == "127.0.0.1" || bind_address == "::1" {
        return true;
    }
    // Try parsing as an IP address directly
    if let Ok(ip) = bind_address.parse::<std::net::IpAddr>() {
        return ip.is_loopback();
    }
    // Fall back to DNS resolution (needs host:port format for ToSocketAddrs)
    format!("{bind_address}:0")
        .to_socket_addrs()
        .map(|addrs| addrs.into_iter().all(|addr| addr.ip().is_loopback()))
        .unwrap_or(false)
}

fn ensure_http_api_bind_auth_safe(config: &ServerConfig) -> Result<()> {
    let bind_is_loopback = bind_address_is_loopback(&config.http.bind_address);
    let wildcard_cors = config.http.cors_origins.iter().any(|origin| origin == "*");

    if !config.auth.enabled && wildcard_cors {
        anyhow::bail!(
            "Refusing to start the HTTP API with auth.enabled=false and wildcard CORS. \
             This would let any browser origin read unauthenticated Cerememory responses. \
             Remove '*' from http.cors_origins or enable auth with configured auth.api_keys."
        );
    }

    if !bind_is_loopback {
        if !config.auth.enabled {
            anyhow::bail!(
                "Refusing to start the HTTP API with auth.enabled=false on non-loopback bind address '{}'. \
                 This would expose an unauthenticated Cerememory API to the network. \
                 Enable auth and terminate TLS in a local reverse proxy, or bind http.bind_address to \
                 localhost, 127.0.0.1, or ::1 for local-only use.",
                config.http.bind_address
            );
        }

        anyhow::bail!(
            "Refusing to start the plaintext HTTP API on non-loopback bind address '{}'. \
             HTTP transport does not terminate TLS. Bind http.bind_address to localhost, \
             127.0.0.1, or ::1 behind a TLS reverse proxy, or use the gRPC TLS listener for \
             network access.",
            config.http.bind_address
        );
    }

    Ok(())
}

fn load_config(cli: &Cli) -> Result<ServerConfig> {
    let mut config =
        ServerConfig::load(cli.config.as_deref()).context("Failed to load configuration")?;

    // CLI flags override config file
    if let Some(data_dir) = &cli.data_dir {
        config.data_dir = data_dir.clone();
    }

    if let Commands::Serve { port, grpc_port } = &cli.command {
        if let Some(port) = port {
            config.http.port = *port;
        }
        if let Some(grpc_port) = grpc_port {
            config.grpc.port = Some(*grpc_port);
        }
    }

    config
        .validate()
        .map_err(|e| anyhow::anyhow!("Invalid configuration: {e}"))?;

    Ok(config)
}

fn build_llm_provider(
    config: &ServerConfig,
) -> Result<Option<Arc<dyn cerememory_core::LLMProvider>>> {
    use cerememory_config::LlmProvider;

    match config.llm.provider {
        LlmProvider::OpenAI => {
            #[cfg(feature = "llm-openai")]
            {
                Ok(Some(Arc::new(
                    cerememory_adapter_openai::OpenAIProvider::new(
                        require_llm_api_key(config)?,
                        config.llm.model.clone(),
                        config.llm.base_url.clone(),
                    )?,
                )))
            }
            #[cfg(not(feature = "llm-openai"))]
            {
                llm_feature_disabled("openai", "llm-openai")
            }
        }
        LlmProvider::Claude => {
            #[cfg(feature = "llm-claude")]
            {
                Ok(Some(Arc::new(
                    cerememory_adapter_claude::ClaudeProvider::new(
                        require_llm_api_key(config)?,
                        config.llm.model.clone(),
                        config.llm.base_url.clone(),
                    )?,
                )))
            }
            #[cfg(not(feature = "llm-claude"))]
            {
                llm_feature_disabled("claude", "llm-claude")
            }
        }
        LlmProvider::Gemini => {
            #[cfg(feature = "llm-gemini")]
            {
                Ok(Some(Arc::new(
                    cerememory_adapter_gemini::GeminiProvider::new(
                        require_llm_api_key(config)?,
                        config.llm.model.clone(),
                        config.llm.base_url.clone(),
                    )?,
                )))
            }
            #[cfg(not(feature = "llm-gemini"))]
            {
                llm_feature_disabled("gemini", "llm-gemini")
            }
        }
        LlmProvider::None => Ok(None),
    }
}

#[cfg(any(feature = "llm-openai", feature = "llm-claude", feature = "llm-gemini"))]
fn require_llm_api_key(config: &ServerConfig) -> Result<String> {
    config
        .llm
        .api_key_exposed()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
        .ok_or_else(|| {
            anyhow::anyhow!("LLM provider '{}' requires an API key", config.llm.provider)
        })
}

#[cfg(any(
    not(feature = "llm-openai"),
    not(feature = "llm-claude"),
    not(feature = "llm-gemini")
))]
fn llm_feature_disabled(
    provider: &str,
    feature: &str,
) -> Result<Option<Arc<dyn cerememory_core::LLMProvider>>> {
    anyhow::bail!(
        "LLM provider '{}' is configured, but this binary was built without the '{}' feature",
        provider,
        feature
    );
}

fn is_storage_lock_error(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    [
        "database already open",
        "cannot acquire lock",
        "failed to acquire lockfile",
        "lockfile",
        "resource temporarily unavailable",
    ]
    .iter()
    .any(|pattern| lower.contains(pattern))
}

fn map_engine_init_error(
    config: &ServerConfig,
    err: cerememory_core::error::CerememoryError,
) -> anyhow::Error {
    match err {
        cerememory_core::error::CerememoryError::Storage(message)
            if is_storage_lock_error(&message) =>
        {
            anyhow::anyhow!(
                "Data directory '{}' is already in use by another Cerememory process.\n\
                 Cerememory opens embedded redb and Tantivy stores directly, so only one \
                 `cerememory serve` or `cerememory mcp` process can use the same data directory \
                 at a time.\n\
                 Stop the other process, use a different `--data-dir`, or share a single \
                 long-lived Cerememory server instead of launching multiple MCP processes \
                 against the same directory.\n\
                 Original storage error: {}",
                config.data_dir,
                message
            )
        }
        other => anyhow::Error::new(other),
    }
}

fn create_engine_from_config(config: &ServerConfig) -> Result<CerememoryEngine> {
    std::fs::create_dir_all(&config.data_dir).context("Failed to create data directory")?;
    let mut engine_config = config.to_engine_config();
    engine_config.llm_provider = build_llm_provider(config)?;
    CerememoryEngine::new(engine_config).map_err(|err| map_engine_init_error(config, err))
}

fn remote_mcp_options(cli: &Cli) -> Option<RemoteMcpOptions> {
    match &cli.command {
        Commands::Mcp {
            server_url,
            server_api_key,
            server_timeout_secs,
        } => Some(RemoteMcpOptions {
            server_url: server_url.clone(),
            server_api_key: server_api_key
                .clone()
                .or_else(|| std::env::var("CEREMEMORY_SERVER_API_KEY").ok())
                .filter(|value| !value.trim().is_empty()),
            server_timeout_secs: *server_timeout_secs,
        }),
        _ => None,
    }
}

fn install_panic_hook() {
    // Install global panic handler to capture panics in structured logs
    std::panic::set_hook(Box::new(|info| {
        let location = info
            .location()
            .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
            .unwrap_or_else(|| "unknown".to_string());
        let payload = if let Some(s) = info.payload().downcast_ref::<&str>() {
            s.to_string()
        } else if let Some(s) = info.payload().downcast_ref::<String>() {
            s.clone()
        } else {
            "unknown panic payload".to_string()
        };
        tracing::error!(location = %location, payload = %payload, "Panic occurred");
    }));
}

/// Initialize tracing subscriber from config.
///
/// `RUST_LOG` env var overrides config if set.
fn init_logging(config: &ServerConfig) {
    // RUST_LOG env var takes priority over config
    let filter = if std::env::var("RUST_LOG").is_ok() {
        EnvFilter::from_default_env()
    } else {
        EnvFilter::try_new(config.log.level.to_string()).unwrap_or_else(|_| EnvFilter::new("info"))
    };

    match config.log.format {
        cerememory_config::LogFormat::Json => {
            tracing_subscriber::fmt()
                .json()
                .with_env_filter(filter)
                .init();
        }
        cerememory_config::LogFormat::Pretty => {
            tracing_subscriber::fmt().with_env_filter(filter).init();
        }
    }
}

/// Initialize logging for stdio transports.
///
/// MCP stdio reserves stdout for JSON-RPC messages, so diagnostics must not be
/// written there.
fn init_stdio_logging(config: &ServerConfig) {
    // RUST_LOG env var takes priority over config
    let filter = if std::env::var("RUST_LOG").is_ok() {
        EnvFilter::from_default_env()
    } else {
        EnvFilter::try_new(config.log.level.to_string()).unwrap_or_else(|_| EnvFilter::new("info"))
    };

    match config.log.format {
        cerememory_config::LogFormat::Json => {
            tracing_subscriber::fmt()
                .json()
                .with_env_filter(filter)
                .with_writer(std::io::stderr)
                .init();
        }
        cerememory_config::LogFormat::Pretty => {
            tracing_subscriber::fmt()
                .with_env_filter(filter)
                .with_writer(std::io::stderr)
                .init();
        }
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    if let Some(remote) = remote_mcp_options(&cli) {
        init_stdio_logging(&ServerConfig::default());
        install_panic_hook();
        cerememory_transport_mcp::serve_stdio_http(
            remote.server_url,
            remote.server_api_key,
            remote
                .server_timeout_secs
                .map(std::time::Duration::from_secs),
        )
        .await?;
        return Ok(());
    }

    let config = load_config(&cli)?;
    init_logging(&config);
    install_panic_hook();

    // Serve uses its own engine lifecycle with background decay + graceful shutdown
    if let Commands::Serve { .. } = &cli.command {
        ensure_http_api_bind_auth_safe(&config)?;

        let engine = Arc::new(create_engine_from_config(&config)?);
        engine.rebuild_coordinator().await?;
        engine.start_background_decay();
        engine.start_background_dream();

        // Shutdown coordination: CancellationToken propagates to all components
        let cancel = tokio_util::sync::CancellationToken::new();

        // Register signal handlers
        let cancel_signal = cancel.clone();
        tokio::spawn(async move {
            let ctrl_c = tokio::signal::ctrl_c();
            #[cfg(unix)]
            {
                match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
                    Ok(mut sigterm) => {
                        tokio::select! {
                            _ = ctrl_c => {},
                            _ = sigterm.recv() => {},
                        }
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "Failed to register SIGTERM handler, using ctrl-c only");
                        let _ = ctrl_c.await;
                    }
                }
            }
            #[cfg(not(unix))]
            {
                let _ = ctrl_c.await;
            }
            tracing::info!("Shutdown signal received, draining connections...");
            cancel_signal.cancel();
        });

        println!("Cerememory v{}", env!("CARGO_PKG_VERSION"));

        // Print startup summary
        let abs_data_dir = std::fs::canonicalize(&config.data_dir)
            .unwrap_or_else(|_| std::path::PathBuf::from(&config.data_dir));
        println!("Data  {}", abs_data_dir.display());
        println!("Config {}", cli.config.as_deref().unwrap_or("(defaults)"));
        let llm_status = match config.llm.provider {
            cerememory_config::LlmProvider::None => "disabled".to_string(),
            provider => format!(
                "{provider} ({})",
                config.llm.model.as_deref().unwrap_or("default")
            ),
        };
        println!("LLM   {llm_status}");

        // Optionally start gRPC server on a separate port.
        let mut grpc_handle: Option<tokio::task::JoinHandle<()>> = None;
        if let Some(grpc_port) = config.grpc.port {
            let engine_grpc = Arc::clone(&engine);
            let grpc_addr = if config.http.bind_address.contains(':') {
                format!("[{}]:{grpc_port}", config.http.bind_address)
            } else {
                format!("{}:{grpc_port}", config.http.bind_address)
            };
            let grpc_keys = config.auth.api_key_strings();
            let grpc_auth_enabled = config.auth.enabled;
            let grpc_cancel = cancel.clone();

            // Load TLS config if paths are provided
            let tls = match (&config.grpc.tls_cert_path, &config.grpc.tls_key_path) {
                (Some(cert_path), Some(key_path)) => {
                    let cert_pem =
                        std::fs::read(cert_path).context("Failed to read TLS cert file")?;
                    let key_pem = std::fs::read(key_path).context("Failed to read TLS key file")?;
                    Some(cerememory_transport_grpc::TlsConfig { cert_pem, key_pem })
                }
                _ => None,
            };

            let grpc_tls_required =
                grpc_auth_enabled || !bind_address_is_loopback(&config.http.bind_address);
            if grpc_tls_required && tls.is_none() {
                anyhow::bail!(
                    "gRPC TLS is required when auth is enabled or the bind address is not loopback"
                );
            }

            // Verify the gRPC port is bindable before starting
            let listener = tokio::net::TcpListener::bind(&grpc_addr)
                .await
                .with_context(|| format!("Failed to bind gRPC port {grpc_port}"))?;
            drop(listener);
            let tls_label = if tls.is_some() { " (TLS)" } else { "" };
            println!("gRPC listening on {grpc_addr}{tls_label}");
            grpc_handle = Some(tokio::spawn(async move {
                if let Err(e) = cerememory_transport_grpc::serve_with_tls(
                    engine_grpc,
                    &grpc_addr,
                    grpc_auth_enabled,
                    grpc_keys,
                    tls,
                    grpc_cancel.cancelled_owned(),
                )
                .await
                {
                    tracing::error!(error = %e, "gRPC server failed");
                }
            }));
        }

        let api_keys = config.auth.api_key_strings();
        if config.auth.enabled {
            println!("Auth  enabled ({} key(s))", api_keys.len());
        }

        // Initialize Prometheus metrics and build router with full middleware config
        let prom_handle = if config.http.metrics_enabled {
            Some(cerememory_transport_http::install_prometheus_recorder())
        } else {
            None
        };
        let http_config = cerememory_transport_http::HttpMiddlewareConfig {
            api_keys,
            auth_enabled: config.auth.enabled,
            cors_origins: config.http.cors_origins.clone(),
            trusted_proxy_cidrs: config.http.trusted_proxy_cidrs.clone(),
            metrics_enabled: config.http.metrics_enabled,
            rate_limit_rps: config.rate_limit.requests_per_second,
            rate_limit_burst: config.rate_limit.burst,
            prometheus_handle: prom_handle,
        };
        let app = cerememory_transport_http::router_with_config(Arc::clone(&engine), http_config);

        let addr = if config.http.bind_address.contains(':') {
            // IPv6 address needs brackets
            format!("[{}]:{}", config.http.bind_address, config.http.port)
        } else {
            format!("{}:{}", config.http.bind_address, config.http.port)
        };
        println!("HTTP  listening on {addr}");
        let http_cancel = cancel.clone();
        let listener = tokio::net::TcpListener::bind(&addr)
            .await
            .with_context(|| format!("Failed to bind HTTP port {}", config.http.port))?;
        axum::serve(
            listener,
            app.into_make_service_with_connect_info::<SocketAddr>(),
        )
        .with_graceful_shutdown(http_cancel.cancelled_owned())
        .await
        .map_err(|e| anyhow::anyhow!("{e}"))?;

        // Shut down gRPC and background tasks concurrently to stay within
        // common service-supervisor stop timeouts.
        let shutdown_timeout = std::time::Duration::from_secs(8);

        let grpc_shutdown = async {
            if let Some(handle) = grpc_handle {
                match tokio::time::timeout(shutdown_timeout, handle).await {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => tracing::warn!(error = %e, "gRPC server task panicked"),
                    Err(_) => tracing::warn!("gRPC server shutdown timed out"),
                }
            }
        };

        let decay_shutdown = async {
            if tokio::time::timeout(shutdown_timeout, engine.stop_background_decay())
                .await
                .is_err()
            {
                tracing::warn!("Background decay shutdown timed out");
            }
        };

        let dream_shutdown = async {
            if tokio::time::timeout(shutdown_timeout, engine.stop_background_dream())
                .await
                .is_err()
            {
                tracing::warn!("Background dream shutdown timed out");
            }
        };

        tokio::join!(grpc_shutdown, decay_shutdown, dream_shutdown);
        tracing::info!("Shutdown complete");
        return Ok(());
    }

    // Healthcheck: lightweight HTTP probe, no engine needed
    if let Commands::Healthcheck { port } = &cli.command {
        let effective_port = port.unwrap_or(config.http.port);
        let bind_addr = &config.http.bind_address;
        let host = if bind_addr == "0.0.0.0" || bind_addr == "::" {
            "127.0.0.1".to_string()
        } else if bind_addr == "localhost" {
            "localhost".to_string()
        } else if bind_addr.contains(':') {
            // IPv6 address — wrap in brackets for URL
            format!("[{bind_addr}]")
        } else {
            bind_addr.clone()
        };
        let url = format!("http://{host}:{effective_port}/health");
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(5))
            .build()
            .context("Failed to build HTTP client")?;
        match client.get(&url).send().await {
            Ok(resp) if resp.status().is_success() => {
                println!("ok");
                return Ok(());
            }
            Ok(resp) => {
                anyhow::bail!("Health check failed: HTTP {}", resp.status());
            }
            Err(e) => {
                anyhow::bail!("Health check failed: {e}");
            }
        }
    }

    if let Commands::AuditVerify { path } = &cli.command {
        let audit_path = path
            .clone()
            .or_else(|| config.to_engine_config().audit_log_path);
        let Some(audit_path) = audit_path else {
            anyhow::bail!(
                "Audit log is disabled by configuration. Provide --path to verify a specific audit log."
            );
        };
        let verification = cerememory_engine::AuditLog::verify_path(&audit_path)?;
        println!("Audit log verified:");
        println!("  path={audit_path}");
        println!("  entries={}", verification.entries);
        println!("  last_sequence={}", verification.last_sequence);
        println!("  head_hash={}", verification.head_hash_hex());
        return Ok(());
    }

    let engine = create_engine_from_config(&config)?;

    // Only rebuild coordinator/indexes for commands that need up-to-date index state.
    let needs_rebuild = matches!(
        &cli.command,
        Commands::Store { .. }
            | Commands::Recall { .. }
            | Commands::StoreRaw { .. }
            | Commands::RecallRaw { .. }
            | Commands::DreamTick { .. }
            | Commands::Consolidate { .. }
            | Commands::SetMode { .. }
            | Commands::Import { .. }
            | Commands::DecayTick { .. }
            | Commands::ReviewTick { .. }
            | Commands::ReviewQueue { .. }
            | Commands::RecordReview { .. }
            | Commands::Forget { .. }
            | Commands::Export { .. }
            | Commands::AuditVerify { .. }
    );
    if needs_rebuild {
        engine.rebuild_coordinator().await?;
    }

    match cli.command {
        Commands::Serve { .. } => unreachable!(),

        Commands::Consolidate {
            strategy,
            min_age_hours,
            min_access_count,
            dry_run,
        } => {
            let req = ConsolidateRequest {
                header: None,
                strategy: parse_consolidation_strategy(&strategy)?,
                min_age_hours,
                min_access_count,
                dry_run,
            };
            let resp = engine.lifecycle_consolidate(req).await?;
            println!(
                "Consolidated: processed={}, migrated={}, compressed={}, pruned={}, semantic_nodes_created={}",
                resp.records_processed,
                resp.records_migrated,
                resp.records_compressed,
                resp.records_pruned,
                resp.semantic_nodes_created
            );
        }

        Commands::SetMode { mode, scope } => {
            let scope = scope.as_deref().map(parse_store_list).transpose()?;
            engine
                .lifecycle_set_mode(SetModeRequest {
                    header: None,
                    mode,
                    scope,
                })
                .await?;
            println!("Recall mode updated to {mode:?}");
        }

        Commands::Store {
            text,
            store,
            embedding,
            meta_json,
        } => {
            let store_type = parse_store_type(&store)?;
            let emb = embedding.map(|s| parse_embedding(&s)).transpose()?;
            let meta = parse_meta_memory_json(meta_json)?;

            let req = EncodeStoreRequest {
                header: None,
                content: MemoryContent {
                    blocks: vec![ContentBlock {
                        modality: Modality::Text,
                        format: "text/plain".to_string(),
                        data: text.into_bytes(),
                        embedding: emb,
                    }],
                    summary: None,
                },
                store: Some(store_type),
                emotion: None,
                context: None,
                metadata: None,
                meta,
                associations: None,
            };

            if store_type == StoreType::Working {
                eprintln!(
                    "Warning: working store is in-memory only and will not persist across restarts"
                );
            }

            let resp = engine.encode_store(req).await?;
            println!(
                "Stored: {} (store: {}, fidelity: {})",
                resp.record_id, resp.store, resp.initial_fidelity
            );
        }

        Commands::StoreRaw {
            text,
            session_id,
            topic_id,
            source,
            speaker,
            visibility,
            secrecy_level,
            meta_json,
        } => {
            let meta = parse_meta_memory_json(meta_json)?;
            let resp = engine
                .encode_store_raw(EncodeStoreRawRequest {
                    header: None,
                    session_id,
                    turn_id: None,
                    topic_id,
                    source: parse_raw_source(&source)?,
                    speaker: parse_raw_speaker(&speaker)?,
                    visibility: parse_raw_visibility(&visibility)?,
                    secrecy_level: parse_secrecy_level(&secrecy_level)?,
                    content: MemoryContent {
                        blocks: vec![ContentBlock {
                            modality: Modality::Text,
                            format: "text/plain".to_string(),
                            data: text.into_bytes(),
                            embedding: None,
                        }],
                        summary: None,
                    },
                    metadata: None,
                    meta,
                })
                .await?;
            println!("{}", serde_json::to_string_pretty(&resp)?);
        }

        Commands::Recall { query, limit, mode } => {
            let recall_mode = match mode.to_lowercase().as_str() {
                "human" => RecallMode::Human,
                "perfect" => RecallMode::Perfect,
                other => anyhow::bail!(
                    "Invalid recall mode '{}'. Valid options: human, perfect",
                    other
                ),
            };

            let req = RecallQueryRequest {
                header: None,
                cue: RecallCue {
                    text: Some(query),
                    ..Default::default()
                },
                stores: None,
                limit,
                min_fidelity: None,
                include_decayed: false,
                reconsolidate: DEFAULT_RECONSOLIDATE,
                activation_depth: DEFAULT_ACTIVATION_DEPTH,
                recall_mode,
            };

            let resp = engine.recall_query(req).await?;
            println!(
                "Found {} memories (total candidates: {})\n",
                resp.memories.len(),
                resp.total_candidates
            );

            for (i, mem) in resp.memories.iter().enumerate() {
                let text = mem.record.text_content().unwrap_or("[non-text]");
                println!(
                    "{}. [{}] score={:.4} fidelity={:.4}",
                    i + 1,
                    mem.record.store,
                    mem.relevance_score,
                    mem.record.fidelity.score
                );
                println!("   ID: {}", mem.record.id);
                println!("   {}", text);
                println!();
            }
        }

        Commands::RecallRaw {
            query,
            session_id,
            limit,
            include_private_scratch,
            include_sealed,
            secrecy_levels,
        } => {
            let secrecy_levels = secrecy_levels
                .as_deref()
                .map(parse_secrecy_levels)
                .transpose()?;
            let resp = engine
                .recall_raw_query(RecallRawQueryRequest {
                    header: None,
                    session_id,
                    query,
                    temporal: None,
                    limit,
                    include_private_scratch,
                    include_sealed,
                    secrecy_levels,
                })
                .await?;
            println!("{}", serde_json::to_string_pretty(&resp)?);
        }

        Commands::Inspect { record_id } => {
            let record = engine
                .introspect_record(RecordIntrospectRequest {
                    header: None,
                    record_id,
                    include_history: true,
                    include_associations: true,
                    include_versions: true,
                })
                .await?;

            println!("{}", serde_json::to_string_pretty(&record)?);
        }

        Commands::Stats => {
            let stats = engine.introspect_stats().await?;
            println!("{}", serde_json::to_string_pretty(&stats)?);
        }

        Commands::DecayTick { duration } => {
            let resp = engine
                .lifecycle_decay_tick(DecayTickRequest {
                    header: None,
                    tick_duration_seconds: Some(duration),
                })
                .await?;

            println!("Decay tick completed:");
            println!("  Records updated: {}", resp.records_updated);
            println!("  Below threshold: {}", resp.records_below_threshold);
            println!("  Pruned: {}", resp.records_pruned);
        }

        Commands::ReviewTick {
            stores,
            limit,
            dry_run,
            include_pinned,
        } => {
            let stores = stores.as_deref().map(parse_store_list).transpose()?;
            let resp = engine
                .lifecycle_review_tick(ReviewTickRequest {
                    header: None,
                    stores,
                    now: None,
                    limit,
                    dry_run,
                    include_pinned,
                })
                .await?;
            println!("{}", serde_json::to_string_pretty(&resp)?);
        }

        Commands::ReviewQueue {
            stores,
            limit,
            include_pinned,
        } => {
            let stores = stores.as_deref().map(parse_store_list).transpose()?;
            let resp = engine
                .introspect_review_queue(ReviewQueueRequest {
                    header: None,
                    stores,
                    now: None,
                    limit,
                    include_pinned,
                    statuses: None,
                })
                .await?;
            println!("{}", serde_json::to_string_pretty(&resp)?);
        }

        Commands::RecordReview {
            record_id,
            outcome,
            content,
            freshness,
            importance,
            volatility,
            source_confidence,
            review_reason,
            superseded_by,
        } => {
            let updated_content = content.map(|text| MemoryContent {
                blocks: vec![ContentBlock {
                    modality: Modality::Text,
                    format: "text/plain".to_string(),
                    data: text.into_bytes(),
                    embedding: None,
                }],
                summary: None,
            });
            let resp = engine
                .lifecycle_record_review(RecordReviewRequest {
                    header: None,
                    record_id,
                    outcome: parse_review_outcome(&outcome)?,
                    reviewed_at: None,
                    freshness,
                    importance,
                    volatility,
                    source_confidence,
                    review_reason,
                    superseded_by,
                    updated_content,
                    updated_metadata: None,
                    updated_meta: None,
                })
                .await?;
            println!("{}", serde_json::to_string_pretty(&resp)?);
        }

        Commands::DreamTick {
            session_id,
            dry_run,
            max_groups,
            include_private_scratch,
            include_sealed,
            promote_semantic,
            secrecy_levels,
        } => {
            let secrecy_levels = secrecy_levels
                .as_deref()
                .map(parse_secrecy_levels)
                .transpose()?;
            let resp = engine
                .lifecycle_dream_tick(DreamTickRequest {
                    header: None,
                    session_id,
                    dry_run,
                    max_groups,
                    include_private_scratch,
                    include_sealed,
                    promote_semantic,
                    secrecy_levels,
                })
                .await?;
            println!("{}", serde_json::to_string_pretty(&resp)?);
        }

        Commands::Forget {
            record_id,
            cascade,
            confirm,
        } => {
            let confirmed = if confirm {
                true
            } else if std::io::stdin().is_terminal() {
                eprintln!(
                    "Warning: This will permanently delete record {record_id}. This cannot be undone."
                );
                eprint!("Are you sure? [y/N] ");
                std::io::stderr().flush()?;
                let mut input = String::new();
                std::io::stdin().read_line(&mut input)?;
                input.trim().eq_ignore_ascii_case("y")
            } else {
                anyhow::bail!(
                    "Forget requires confirmation. Use --confirm flag in non-interactive mode."
                );
            };

            if !confirmed {
                println!("Aborted.");
                return Ok(());
            }

            let deleted = engine
                .lifecycle_forget(ForgetRequest {
                    header: None,
                    record_ids: Some(vec![record_id]),
                    store: None,
                    temporal_range: None,
                    cascade,
                    confirm: true,
                })
                .await?;

            println!("Deleted {deleted} record(s)");
        }

        Commands::Export {
            output,
            format,
            stores,
            include_raw_journal,
            encrypt,
            overwrite,
            encryption_key,
            encryption_key_stdin,
        } => {
            if encryption_key.is_some() && encryption_key_stdin {
                anyhow::bail!("Use either --encryption-key or --encryption-key-stdin, not both.");
            }
            if encrypt && encryption_key.is_none() && !encryption_key_stdin {
                anyhow::bail!(
                    "--encrypt requires either --encryption-key or --encryption-key-stdin"
                );
            }
            let encryption_key = if encryption_key_stdin {
                Some(read_secret_from_stdin("Export encryption passphrase")?)
            } else {
                encryption_key
            };
            let stores = stores.as_deref().map(parse_store_list).transpose()?;
            let req = ExportRequest {
                header: None,
                format,
                stores,
                include_raw_journal,
                encrypt,
                encryption_key,
            };
            let (bytes, resp) = engine.lifecycle_export(req).await?;

            write_archive_file(&output, &bytes, overwrite)?;
            println!(
                "Exported {} records to {output} ({} bytes, archive_id={}, checksum={})",
                resp.record_count,
                bytes.len(),
                resp.archive_id,
                resp.checksum
            );
        }

        Commands::Import {
            path,
            strategy,
            decryption_key,
            decryption_key_stdin,
            conflict_resolution,
        } => {
            if decryption_key.is_some() && decryption_key_stdin {
                anyhow::bail!("Use either --decryption-key or --decryption-key-stdin, not both.");
            }
            let decryption_key = if decryption_key_stdin {
                Some(read_secret_from_stdin("Import decryption passphrase")?)
            } else {
                decryption_key
            };
            let max_archive_size = if decryption_key.is_some() {
                cerememory_archive::MAX_ENCRYPTED_ARCHIVE_SIZE
            } else {
                cerememory_archive::MAX_ARCHIVE_SIZE
            };
            let archive_metadata =
                std::fs::metadata(&path).context("Failed to inspect archive file")?;
            if archive_metadata.len() > max_archive_size as u64 {
                anyhow::bail!(
                    "Archive file is too large: {} bytes (max {}). Refusing to read it into memory.",
                    archive_metadata.len(),
                    max_archive_size
                );
            }
            let bytes = std::fs::read(&path).context("Failed to read archive file")?;
            let archive_id = std::path::Path::new(&path)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("cli-import")
                .to_string();
            let imported = engine
                .lifecycle_import(ImportRequest {
                    header: None,
                    archive_id,
                    strategy: parse_import_strategy(&strategy)?,
                    conflict_resolution: parse_conflict_resolution(&conflict_resolution)?,
                    decryption_key,
                    archive_data: Some(bytes),
                })
                .await?;
            println!("Imported {imported} records from {path}");
        }

        Commands::MigrateStoreEncryption { confirm } => {
            let confirmed = if confirm {
                true
            } else if std::io::stdin().is_terminal() {
                eprintln!(
                    "Warning: This will rewrite existing persistent redb payloads. \
                     After migration, those records require the configured store encryption passphrase."
                );
                eprint!("Are you sure? [y/N] ");
                std::io::stderr().flush()?;
                let mut input = String::new();
                std::io::stdin().read_line(&mut input)?;
                input.trim().eq_ignore_ascii_case("y")
            } else {
                anyhow::bail!(
                    "Store encryption migration requires confirmation. Use --confirm in non-interactive mode."
                );
            };

            if !confirmed {
                println!("Aborted.");
                return Ok(());
            }

            let stats = engine.migrate_store_encryption().await?;
            println!("Store encryption migration completed:");
            println!(
                "  raw_journal: total={}, migrated={}, already_encrypted={}",
                stats.raw_journal.records_total,
                stats.raw_journal.records_migrated,
                stats.raw_journal.records_already_encrypted
            );
            println!(
                "  episodic: total={}, migrated={}, already_encrypted={}",
                stats.episodic.records_total,
                stats.episodic.records_migrated,
                stats.episodic.records_already_encrypted
            );
            println!(
                "  semantic: total={}, migrated={}, already_encrypted={}",
                stats.semantic.records_total,
                stats.semantic.records_migrated,
                stats.semantic.records_already_encrypted
            );
            println!(
                "  procedural: total={}, migrated={}, already_encrypted={}",
                stats.procedural.records_total,
                stats.procedural.records_migrated,
                stats.procedural.records_already_encrypted
            );
            println!(
                "  emotional: total={}, migrated={}, already_encrypted={}",
                stats.emotional.records_total,
                stats.emotional.records_migrated,
                stats.emotional.records_already_encrypted
            );
            println!(
                "  vector_index: total={}, migrated={}, already_encrypted={}",
                stats.vector_index.records_total,
                stats.vector_index.records_migrated,
                stats.vector_index.records_already_encrypted
            );
        }

        Commands::Healthcheck { .. } => unreachable!("Handled above"),
        Commands::AuditVerify { .. } => unreachable!("Handled above"),
        Commands::Mcp { .. } => unreachable!("Handled above"),
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_redb_lock_error_messages() {
        assert!(is_storage_lock_error(
            "Failed to open redb database: Database already open. Cannot acquire lock."
        ));
    }

    #[test]
    fn engine_init_lock_error_includes_actionable_guidance() {
        let config = ServerConfig {
            data_dir: "/tmp/cerememory-locktest".to_string(),
            ..ServerConfig::default()
        };

        let err = map_engine_init_error(
            &config,
            cerememory_core::error::CerememoryError::Storage(
                "Failed to open redb database: Database already open. Cannot acquire lock."
                    .to_string(),
            ),
        );

        let message = err.to_string();
        assert!(message.contains("already in use by another Cerememory process"));
        assert!(message.contains(&config.data_dir));
        assert!(message.contains("multiple MCP processes"));
    }

    #[test]
    fn non_lock_storage_errors_are_preserved() {
        let config = ServerConfig::default();
        let err = map_engine_init_error(
            &config,
            cerememory_core::error::CerememoryError::Storage("disk is full".to_string()),
        );

        assert_eq!(err.to_string(), "Storage error: disk is full");
    }

    #[test]
    fn recall_limit_parser_rejects_values_above_transport_budget() {
        assert!(parse_recall_limit("0").is_err());
        assert_eq!(
            parse_recall_limit(&MAX_RECALL_LIMIT.to_string()).unwrap(),
            MAX_RECALL_LIMIT
        );
        let err = parse_recall_limit(&(MAX_RECALL_LIMIT + 1).to_string()).unwrap_err();
        assert!(err.contains("limit must be between"));
    }

    #[test]
    fn write_archive_file_refuses_overwrite_without_flag() {
        let dir = std::env::temp_dir().join(format!("cerememory-cli-export-{}", Uuid::now_v7()));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("backup.cma");
        let path_str = path.to_string_lossy().to_string();

        write_archive_file(&path_str, b"first", false).unwrap();
        let err = write_archive_file(&path_str, b"second", false).unwrap_err();
        assert!(err.to_string().contains("Refusing to overwrite"));
        assert_eq!(std::fs::read(&path).unwrap(), b"first");

        write_archive_file(&path_str, b"second", true).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"second");

        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_dir(dir);
    }

    #[test]
    fn http_api_allows_auth_disabled_on_loopback_bind() {
        for bind_address in ["localhost", "127.0.0.1", "::1"] {
            let mut config = ServerConfig::default();
            config.auth.enabled = false;
            config.http.bind_address = bind_address.to_string();

            ensure_http_api_bind_auth_safe(&config).unwrap();
        }
    }

    #[test]
    fn http_api_rejects_plaintext_non_loopback_bind_when_auth_enabled() {
        let mut config = ServerConfig::default();
        config.auth.enabled = true;
        config.http.bind_address = "0.0.0.0".to_string();

        let err = ensure_http_api_bind_auth_safe(&config).unwrap_err();
        let message = err.to_string();
        assert!(message.contains("plaintext HTTP API"), "{message}");
        assert!(message.contains("0.0.0.0"), "{message}");
        assert!(message.contains("TLS"), "{message}");
    }

    #[test]
    fn http_api_rejects_auth_disabled_on_non_loopback_bind() {
        for bind_address in ["0.0.0.0", "::", "192.0.2.10"] {
            let mut config = ServerConfig::default();
            config.auth.enabled = false;
            config.http.bind_address = bind_address.to_string();

            let err = ensure_http_api_bind_auth_safe(&config).unwrap_err();
            let message = err.to_string();
            assert!(message.contains("auth.enabled=false"), "{message}");
            assert!(message.contains(bind_address), "{message}");
            assert!(message.contains("Enable auth"), "{message}");
            assert!(message.contains("localhost"), "{message}");
        }
    }

    #[test]
    fn http_api_rejects_wildcard_cors_without_auth() {
        let mut config = ServerConfig::default();
        config.auth.enabled = false;
        config.http.bind_address = "127.0.0.1".to_string();
        config.http.cors_origins = vec!["*".to_string()];

        let err = ensure_http_api_bind_auth_safe(&config).unwrap_err();
        let message = err.to_string();
        assert!(message.contains("wildcard CORS"), "{message}");
        assert!(message.contains("auth.enabled=false"), "{message}");
    }

    #[test]
    fn remote_mcp_options_extracts_server_settings_without_local_config() {
        let cli = Cli {
            data_dir: Some("/tmp/ignored".to_string()),
            config: Some("/tmp/ignored.toml".to_string()),
            command: Commands::Mcp {
                server_url: "http://127.0.0.1:8420".to_string(),
                server_api_key: Some("secret".to_string()),
                server_timeout_secs: Some(120),
            },
        };

        let remote = remote_mcp_options(&cli).unwrap();
        assert_eq!(remote.server_url, "http://127.0.0.1:8420");
        assert_eq!(remote.server_api_key.as_deref(), Some("secret"));
        assert_eq!(remote.server_timeout_secs, Some(120));
    }

    #[test]
    fn remote_mcp_timeout_must_be_non_zero() {
        let parsed = Cli::try_parse_from([
            "cerememory",
            "mcp",
            "--server-url",
            "http://127.0.0.1:8420",
            "--server-timeout-secs",
            "0",
        ]);

        assert!(parsed.is_err());
    }

    #[test]
    fn remote_mcp_requires_server_url() {
        let parsed = Cli::try_parse_from(["cerememory", "mcp"]);

        assert!(parsed.is_err());
    }

    #[test]
    fn migrate_store_encryption_command_parses_confirm_flag() {
        let cli =
            Cli::try_parse_from(["cerememory", "migrate-store-encryption", "--confirm"]).unwrap();

        match cli.command {
            Commands::MigrateStoreEncryption { confirm } => assert!(confirm),
            _ => panic!("expected migrate-store-encryption command"),
        }
    }

    #[test]
    fn audit_verify_command_parses_optional_path() {
        let cli = Cli::try_parse_from(["cerememory", "audit-verify", "--path", "/tmp/audit.jsonl"])
            .unwrap();

        match cli.command {
            Commands::AuditVerify { path } => {
                assert_eq!(path.as_deref(), Some("/tmp/audit.jsonl"));
            }
            _ => panic!("expected audit-verify command"),
        }
    }
}
