# ADR 0002: Response caching — parked implementation, decided design

- Status: Proposed (parked until Milestone 4 completes)
- Date: 2026-12-10

## Context

On CPU-local deployments, answer latency is dominated by sequential LLM
generation + critic calls (~60–80s measured locally), and every repeated
question pays that cost again. A response cache would improve both latency
and token/compute cost on hits. However, a cache keyed only by question
text would leak answers across tenants, serve stale answers after corpus
or profile changes, and poison itself with failed generations. The
accelerator sells measured, enterprise-grade onboarding, so cache promises
must rest on design guarantees and measured hit rates, not assumptions.

Today the platform has **no query-response cache** (verified in code):
only in-process embedding-provider objects and public model files are
cached. Sensitive persisted data today is the vector index (chunk text),
job payloads/results in the app DB, and metadata-only telemetry.

## Decision

**Park the implementation; adopt the design now.** Revisit after the
Milestone 4 arc (tenant isolation completion, durable jobs, production
hardening) finishes. When built, the first increment will be:

- **Exact-match full-response cache only** (semantic caching deferred
  until the PR-D evaluation harness can calibrate its threshold on a
  golden set per archetype).
- **Cache key** = tenant + profile id/version + active-corpus namespace
  generation + normalized query + task parameters/filters +
  authorization scope. Query text alone is never a key.
- **Tenant-isolated storage** (tenant-prefixed keys / RLS-scoped table),
  encrypted at rest with per-tenant envelope keys, TLS in transit,
  short TTL, size caps, and purge on corpus/profile/ACL change and on
  tenant offboarding.
- **Only critic-passed successes are cached**; errors and insufficient-
  evidence rejections are never cached.
- Cross-tenant negative tests (identical question, different tenant →
  never a hit) are the acceptance gate.

## Prerequisites before building (instrument first)

1. Telemetry records a tenant-scoped, hashed repeat-question signal so
   the exact-repeat rate is *measured* per archetype before any cache
   is built. Implement when that rate is ≳10–15% in a target workload
   or a client's latency SLA requires it.
2. Terminal-job payload purge/retention implemented (app DB holds
   prompts/results today).
3. Encryption/KMS approach selected per deployment (local POC may use
   OS disk encryption; enterprise uses KMS-backed envelope keys).
4. UI login flow and telemetry tenant scoping complete.

## Consequences

- No latency/token benefit is claimed for the accelerator until cache
  hit rates are measured on real client-like workloads.
- Current architecture (tenant namespaces, profile stamps, active-corpus
  manifest, evaluation harness) already contains every ingredient the
  cache key and invalidation design needs, so parking costs nothing
  architecturally.
- Revisit trigger: Milestone 4 completion, or earlier if a signed client
  workload demonstrates a repeat rate/latency SLA that requires it —
  in which case this ADR moves from Proposed to Accepted with the
  measured numbers attached.
