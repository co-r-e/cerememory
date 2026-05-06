# Architecture Decision Records

This directory contains the Architecture Decision Records (ADRs) for Cerememory.

| ADR | Decision | Status |
|-----|----------|--------|
| [ADR-001](../cerememory-adr.pdf) | Rust as core implementation language | Accepted |
| [ADR-002](../cerememory-adr.pdf) | Embedded multi-engine storage architecture | Accepted |
| [ADR-003](../cerememory-adr.pdf) | Tokio + rayon dual-pool concurrency | Accepted |
| [ADR-004](../cerememory-adr.pdf) | Weighted BFS spreading activation | Accepted |
| [ADR-005](../cerememory-adr.pdf) | Modified power-law decay model | Accepted |
| [ADR-006](../cerememory-adr.pdf) | Trait-based LLM adapters and historical SDK design | Accepted |
| [ADR-007](../cerememory-adr.pdf) | MessagePack internal + JSON Lines CMA archive | Accepted |
| [ADR-008](../cerememory-adr.pdf) | Cargo workspace monorepo | Accepted |
| [ADR-009](009-secure-at-rest.md) | Secure-at-rest scope | Accepted |
| [ADR-010](010-tamper-evident-audit-log.md) | Tamper-evident audit log | Accepted |
| [ADR-011](011-adaptive-review-and-freshness.md) | Adaptive review and freshness scheduling | Accepted |

See [cerememory-adr.pdf](../cerememory-adr.pdf) for the original ADR document
with detailed context, rationale, and consequences for ADR-001 through ADR-008.
Some distribution surfaces described there, including Python/TypeScript SDKs and
native bindings, were later removed from the active repository. The current
source-distributed Rust workspace is authoritative for live contribution work.
