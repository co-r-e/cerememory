# ADR-011: Adaptive Review and Freshness Scheduling

## Status

Accepted

## Implementation Status

Implemented in the Rust workspace. `MemoryRecord` carries `ReviewState`, legacy
records decode through `serde(default)`, and the engine exposes explicit
non-agentic operations through CLI, HTTP, gRPC, and MCP:

- `lifecycle.review_tick`
- `lifecycle.record_review`
- `introspect.review_queue`

The review layer remains a scheduler and evidence-tracking mechanism. It does
not browse, call tools, contact external services, or rewrite facts without an
explicit client or operator action.

## Context

Cerememory already has human-like memory dynamics:

- power-law fidelity decay
- noise accumulation
- reconsolidation on recall
- stability boosts after retrieval
- consolidation from episodic memory into semantic memory

This is close to spaced repetition in one important way: a recalled memory is
reinforced and therefore decays more slowly. The current model does not,
however, schedule future review. It also does not treat frequent access as a
freshness or truth-maintenance signal.

For study tools, SRS usually assumes each card remains valid and should be kept
alive. Agent memory has a different risk profile. A frequently used memory can
be important, but it can also be dangerous when it describes a changing fact:
user preferences, project status, API behavior, credentials policy, deployment
state, dependency versions, or external claims.

The design must therefore separate two questions:

- **Strength**: how durable and easy to recall is this memory?
- **Freshness**: how likely is this memory still safe to use as current truth?

## Decision

Add an adaptive review layer beside the existing decay layer. Decay continues to
model memory fidelity. Review state models staleness, volatility, and the next
time a memory should be checked.

The review layer must remain non-agentic. Cerememory may compute due review
candidates and record review outcomes, but it must not autonomously browse,
call tools, contact services, or rewrite facts without an explicit client or
operator action.

### Data Model

Add optional review state to curated `MemoryRecord`s. Raw journal records remain
preserved evidence and are not directly scheduled for freshness review.

Recommended shape:

```rust
pub struct ReviewState {
    pub schema_version: u32,
    pub status: ReviewStatus,
    pub importance: f64,
    pub volatility: f64,
    pub freshness: f64,
    pub source_confidence: Option<f64>,
    pub last_reviewed_at: Option<DateTime<Utc>>,
    pub next_review_at: Option<DateTime<Utc>>,
    pub review_count: u32,
    pub stale_count: u32,
    pub review_reason: Option<String>,
}

pub enum ReviewStatus {
    Unknown,
    Current,
    Due,
    Stale,
    Superseded,
    NeedsEvidence,
    Pinned,
}
```

All numeric fields are normalized to `0.0..=1.0` except counters. Defaults must
be backward-compatible through `serde(default)`.

Field intent:

- `importance`: how costly it would be to forget or miss this memory.
- `volatility`: how likely the content is to change outside Cerememory.
- `freshness`: current confidence that the content remains valid now.
- `source_confidence`: confidence in the evidence backing the content.
- `status`: operational state for recall, review queues, and UI presentation.
- `next_review_at`: scheduler output, not a promise that Cerememory will act.

Existing `MetaMemory.confidence`, `evidence`, and `source_record_ids` remain the
right place for why a memory was believed. `ReviewState` is lifecycle state:
when to re-check it and how stale it currently is.

### Strength Model

Keep the current reconsolidation path:

- recall increments `access_count`
- recall updates `last_accessed_at`
- recall boosts `fidelity.stability`
- recall increments `fidelity.reinforcement_count`

Use `stability`, not raw `access_count`, as the primary decay-resistance signal.
`access_count` is a usage history signal and must not dominate semantic
relevance.

When a review score needs memory strength, derive it from bounded signals:

```text
strength =
  0.50 * normalize_log(stability)
+ 0.25 * fidelity.score
+ 0.15 * normalize_log(reinforcement_count)
+ 0.10 * normalize_log(access_count)
```

This keeps repeated use meaningful without creating a popularity lock-in where
old high-traffic memories always outrank newer, more relevant memories.

### Freshness Model

Compute freshness independently from fidelity:

```text
freshness = clamp01(
  source_confidence
  * time_freshness(age_since_review_or_update, volatility)
  * contradiction_penalty
  * supersession_penalty
)
```

If `source_confidence` is unknown, use a conservative default by store:

| Store | Default Source Confidence | Default Volatility |
|-------|---------------------------|--------------------|
| Working | 0.50 | 0.90 |
| Episodic | 0.70 | 0.50 |
| Semantic | 0.75 | 0.35 |
| Procedural | 0.70 | 0.45 |
| Emotional | 0.65 | 0.25 |

Volatility should be raised when content contains or is tagged as:

- current project state
- release status
- dependency or API behavior
- policy, permission, credential, or security claims
- scheduled events or dates
- external service state

Volatility should be lowered for:

- durable user preferences
- historical conversation facts
- stable project decisions
- local design rationale with preserved raw evidence

### Review Scheduling

Schedule review with an SRS-like interval, but make volatility the dominant
force for changing facts:

```text
base_interval = store_default_interval(store)
strength_multiplier = 1.0 + 4.0 * strength
volatility_multiplier = 1.0 + 6.0 * volatility
freshness_multiplier = 0.5 + freshness

next_interval =
  base_interval
  * strength_multiplier
  * freshness_multiplier
  / volatility_multiplier
```

Recommended base intervals:

| Store | Base Interval |
|-------|---------------|
| Working | 1 hour |
| Episodic | 3 days |
| Semantic | 30 days |
| Procedural | 21 days |
| Emotional | 60 days |

Minimum and maximum intervals should be configurable. A safe initial range:

- minimum: 15 minutes
- maximum: 180 days

The base intervals, store-level source confidence/volatility defaults,
strength weights, review-priority weights, and recall freshness adjustments
should be exposed as policy configuration. The built-in values are safe
defaults, not a claim that one coefficient set fits every deployment.

Review is due when:

- `now >= next_review_at`
- `status` is `Unknown`, `Due`, `Stale`, or `NeedsEvidence`
- a newer memory contradicts or supersedes it
- metadata marks it as high-volatility and it has not been reviewed since the
  last relevant raw evidence or curated update

### Recall Behavior

Recall should continue to prioritize query relevance. Freshness is a bounded
adjustment and an output annotation, not a hard default filter.

Recommended scoring shape:

```text
final_relevance =
  semantic_or_text_score
+ activation_bonus
+ bounded_usage_prior
+ bounded_freshness_bonus
- stale_penalty
```

Constraints:

- `bounded_usage_prior` must be logarithmic and capped.
- stale memories may still be returned when they are the best semantic match.
- stale or due memories should carry review metadata in introspection and, in a
  later protocol revision, recall output annotations.
- clients may opt into `exclude_stale` or `prefer_fresh` behavior, but default
  recall should not silently hide relevant memory.

This avoids the failure mode where an old but frequently accessed memory keeps
winning simply because `access_count` is large.

### Lifecycle Operations

Add explicit lifecycle and introspection operations:

- `lifecycle.review_tick`
- `lifecycle.record_review`
- `introspect.review_queue`

`lifecycle.review_tick` scans curated stores and returns due candidates ordered
by review priority. It may update `status` from `Current` to `Due`, but it does
not verify content by itself.

Recommended request:

```rust
pub struct ReviewTickRequest {
    pub header: Option<CMPHeader>,
    pub stores: Option<Vec<StoreType>>,
    pub now: Option<DateTime<Utc>>,
    pub limit: u32,
    pub dry_run: bool,
    pub include_pinned: bool,
}
```

Recommended candidate:

```rust
pub struct ReviewCandidate {
    pub record_id: Uuid,
    pub store: StoreType,
    pub priority: f64,
    pub status: ReviewStatus,
    pub importance: f64,
    pub volatility: f64,
    pub freshness: f64,
    pub last_reviewed_at: Option<DateTime<Utc>>,
    pub next_review_at: Option<DateTime<Utc>>,
    pub reasons: Vec<String>,
}
```

`lifecycle.record_review` records the result of a client, operator, or adapter
review:

```rust
pub enum ReviewOutcome {
    Confirmed,
    Updated,
    Superseded,
    Contradicted,
    NeedsEvidence,
    Pinned,
    Unpinned,
}
```

Outcomes update review state:

- `Confirmed`: raise freshness, lower volatility slightly, schedule later.
- `Updated`: write content through the existing update path, reset freshness,
  schedule based on the new volatility.
- `Superseded`: mark the old memory superseded and add a meta edge to the new
  record.
- `Contradicted`: lower freshness, mark stale or needs evidence, preserve both
  memories and their evidence.
- `NeedsEvidence`: keep recallable but annotate as unsafe to rely on.
- `Pinned`: prevent pruning and suppress automatic stale penalties, but still
  expose due-review metadata.

### Integration With Existing Dynamics

Decay remains about fidelity. A memory can be high-fidelity but stale, or
low-fidelity but still historically true.

Reconsolidation remains about strength. Retrieval should update strength even
when the memory is stale, because the fact that a stale memory keeps appearing
is itself important.

Consolidation should use `access_count` as one signal, but it should carry
review state into semantic memories. High-access volatile episodic memories
should not become unqualified durable semantic facts without evidence.

Dream ticks may infer initial `importance`, `volatility`, and `source_confidence`
from raw journal metadata, but should not perform external verification.

Export/import must include review state. Missing review state on older archives
must default to `Unknown` without rejecting the import.

Audit logging should include review state changes without memory body text.

### Non-Goals

This design does not add:

- autonomous browsing or external verification
- hidden agent behavior inside the core engine
- automatic deletion just because a memory is stale
- review scheduling for raw journal records
- a global truth resolver that overwrites conflicting memories
- `access_count` as a dominant recall ranking factor

### Failure Modes and Mitigations

| Failure Mode | Mitigation |
|--------------|------------|
| Popular old memories dominate recall | Cap usage prior and keep semantic score primary |
| Important facts become stale silently | Schedule high-importance/high-volatility review sooner |
| Stale facts disappear and become uninspectable | Annotate by default; filtering is opt-in |
| Review metadata becomes another source of false certainty | Preserve source evidence and confidence separately |
| Core turns into an autonomous agent | Review tick only returns candidates; clients perform action |
| Too many review candidates | Priority sort by importance, volatility, freshness loss, and access recency |

### Acceptance Criteria

An implementation of this ADR should prove:

- existing records deserialize with default review state
- review scheduling is deterministic for fixed inputs
- high-volatility memories become due sooner than low-volatility memories with
  equal strength
- higher stability extends review intervals only within configured caps
- stale memories are annotated or penalized without disappearing by default
- `access_count` affects recall only through a capped usage prior
- `lifecycle.review_tick` performs no external I/O
- `lifecycle.record_review` preserves audit evidence and does not log memory
  body text
- export/import round-trips review state
