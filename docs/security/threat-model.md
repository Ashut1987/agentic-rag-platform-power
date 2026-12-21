# Threat model

This threat model describes the shipped system at the Milestone 5 pilot
boundary: a controlled, single-host, consultant-led pilot. It lists what
is protected, where trust changes, the important attack paths, the
controls in code today, and — explicitly — the claims this system does
not make.

## Assets

- Tenant corpora: ingested document chunks, embeddings, and the
  active-corpus manifests that point at them (per-tenant namespaces).
- App DB contents: user password hashes (Argon2id), refresh-token and
  API-key hashes (SHA-256), tenant/role assignments, durable job
  payloads and results. Job payloads and results can contain document
  text, so the app DB is sensitive at rest even though secrets inside it
  are hashed.
- Runtime secrets: `AUTH_JWT_SECRET`, OIDC client configuration,
  Postgres credentials (least-privilege roles), Pinecone API key in the
  demo profile, and the model-endpoint key.
- Prompt and generation traffic between the API/worker and the
  configured OpenAI-compatible model endpoint.
- Telemetry metadata: request routes, status/latency, tenant ids,
  hashed queries, critic outcomes, and LLM token counts. Telemetry
  stores no prompts or responses.
- Release integrity: GHCR images, version tags, and the GitHub Actions
  identity that publishes them.
- Host resources: local model endpoint, Hugging Face/ONNX model cache,
  and the host filesystem holding `.env` and model weights.

## Trust boundaries

1. **Client → API.** Requests are schema-validated; task types must be
   registered workflows. In auth-enabled modes every endpoint sits
   behind a principal: disabled-dev (loopback only), local
   Argon2id+JWT, OIDC via JWKS, scoped API keys, or hybrid. Scope
   checks use AND semantics — a principal must hold every scope an
   endpoint requires, or the tenant-wide `*` scope of owner/admin.
2. **Tenant → tenant.** Isolation is enforced in layers: per-tenant
   namespaces (`<base>-<slug>`), DB-stored tenant profiles with a
   stamped-profile check that fails explicitly on mismatch, principal
   tenant propagation into workflow state, tenant-scoped telemetry,
   and — in the accelerator topology — Postgres least-privilege roles
   (`rag_owner` ingest/DDL vs `rag_app` runtime DML) plus RLS policies.
   Job reads are tenant-scoped and additionally require `jobs:read`;
   monitor/ingestor roles cannot read job results.
3. **API/worker → vector store.** The store receives embeddings and
   tenant-scoped queries. Pinecone (demo) is a hosted third party;
   pgvector (accelerator) runs in the pilot's own Postgres.
4. **API/worker → model endpoint.** Questions, retrieved chunks, and
   drafts are sent to the single configured OpenAI-compatible endpoint.
   Whatever that endpoint logs or retains is a deployment property,
   not a code guarantee; pilot contracts must pin it down per client.
5. **Documents → model (indirect prompt injection).** Ingested text is
   untrusted input that later enters the prompt context. A crafted
   document can attempt to steer generation or extraction. Ingestion
   is a deliberate human-gated seeding step, never automatic capture
   from an open feed.
6. **CI/release → registry.** Pinned actions, read-only workflow
   defaults, separate publish permissions, SBOM/provenance, and
   secret scanning protect the path from commit to GHCR image digest.

## Key threats and controls today

### Indirect prompt injection via documents

Retrieved chunks are quoted to the generator as evidence, citations are
attached per chunk, and a schema-bound critic checks that claims are
grounded in the retrieved context and that the answer is relevant —
unsupported claims force rejection/retry in the graph workflow.
Extraction validates model output against a strict schema.
Residual risk: a critic is a model behaviour control, not a proof;
answers are only as trustworthy as the corpus and the critic sample
reviewed for a pilot. Client golden sets include adversarial cases.
Shipped prompt-injection fixtures are *plumbing* regression tests
(whole-response critic parsing, citation-as-data, schema-checked
extraction) with scripted fake models — they are never evidence of
resistance to a real model following embedded instructions.

### Critic fail-open behaviour (explicit)

If critic output is malformed after one bounded retry (schema-bound,
then plain-prompt fallback), the answer is returned **without critic
verification**: `critic_passed=null` with a client-visible warning in
the task response (`warnings`), and `critic_passed=null` in telemetry.
This fail-open choice protects availability against flaky local model
servers. It never presents unverified output as a pass — clients and
pilot reviewers must treat `null` as "not measured" and sample-review
those answers. A parse failure is deliberately never converted into an
evidence rejection (which would misreport system health) nor into a
silent pass (which would misreport answer quality).

### Credential and session attacks

- Passwords: Argon2id hashes only; passwords are prompted/provisioned,
  never logged.
- JWT access tokens are short-lived; refresh sessions rotate and are
  stored as SHA-256 hashes, revocable per session.
- API keys are stored hashed, can be scoped per key, expire, and can
  be revoked; raw keys print once at creation.
- OIDC verifies signatures against the IdP JWKS and links users
  just-in-time by subject; password login is disabled in pure OIDC mode.
  Where an `email` claim would be trusted for linking/JIT provisioning,
  `OIDC_REQUIRE_EMAIL_VERIFIED` (forced by the regulated stake preset)
  additionally requires the IdP's `email_verified` assertion. The
  accelerator profile *requires* it for `oidc`/`hybrid` deployments
  (R3): startup fails closed unless it is set, or the operator sets
  the explicit documented-risk override
  `ACCELERATOR_ALLOW_UNVERIFIED_OIDC_EMAIL=true`, which logs a loud
  startup warning recording the accepted account-linking risk.
- The accelerator profile rejects the empty/demo-default model-endpoint
  key: `LOCAL_MODEL_API_KEY` must be explicitly set to a non-default
  value, so a silent demo fallback cannot run in a pilot deployment.
- Rate limiting: per-identity limits; the accelerator profile requires
  a non-zero limit with the shared Postgres limiter store and refuses
  to start otherwise. The limiter tolerates least-privilege roles via
  a pre-provisioned `rate_hits` table.

### Tenant escape

Cross-tenant reads are denied at the routing layer (tenant-scoped
namespace/profile/corpus), at the job layer (tenant-filtered queries
return 404 across tenants), and at the telemetry layer (rows carry the
owning tenant). Negative tests cover: tenant B token reading tenant A
jobs (404), tenant B querying tenant A corpus (no sources returned),
reader attempting job cancellation (403), and non-monitor roles
reading monitoring (403). RLS in Postgres is defence in depth behind
the application filter, with the table owner role doing ingest.

### Data exposure through jobs and telemetry

Job payloads/results live in the app DB; terminal payloads are purged
after `JOB_PAYLOAD_RETENTION_DAYS`. Telemetry records metadata and
hashed queries only. The same purge discipline is what an operator
must also apply to backups, volume snapshots, and logs — those are
operations procedures, covered in the backup/restore runbook, and are
frequently where pilot data actually leaks.

### Supply chain and container surface

Non-root images, read-only root filesystems, dropped capabilities,
`no-new-privileges`, loopback-only host port bindings, split
torch-free API image (ONNX runtime default — a materially smaller
attack surface than a full torch install), pinned HF model revisions,
and CI secret/dependency/CodeQL/container scanning.

### Worker/plugin boundary (Milestone 7)

Workers and pipelines are **trusted in-repo code, not plugins**.
Registration requires deploying Python code (a `WorkerSpec` carries a
callable handler; `register_pipeline()` takes a code-built
`PipelineSpec` whose conditional routes name reviewed predicate
functions). There is no hot-loading, no YAML-loaded behaviour, no
LLM-chosen routing, and no tool/credential brokering for workers.
Registering a worker is therefore a code-review act with the same
trust as any library code in the image; per-worker timeouts/retries
bound runaway execution but are not a sandbox against malicious code.
Tenant context reaches workers only through the same principal
propagation as before (`tenant_scoped` specs read the propagated
tenant from state/context).

### Scheduler and webhook boundaries (Milestone 8)

- **Scheduler admin is operator CLI, not HTTP.** Schedules are created
  via `agentic-rag-worker schedules add` on the host/container —
  the same trust level as deploying code. Payload templates are
  stores as JSON and must be secret-free by construction; materialised
  jobs carry the schedule's tenant and least-privilege scopes, and
  firing is idempotency-keyed + CAS-advanced so a compromised or
  duplicated poller cannot double-execute a slot.
- **Alert webhook is an egress boundary.** `ALERT_WEBHOOK_URL` POSTs
  carry event metadata only (kind, timestamps, job/schedule names,
  counts) — never prompts, payloads, or results. The URL itself may
  embed a token and is therefore a secret in the env file; only
  http/https schemes are accepted, deliveries time out at 3s, and
  failures are logged and swallowed so alerting availability never
  gates job execution.

### Agent Studio creation plane (Milestone 12)

The Studio is a **control plane** over the same kernel: a draft-only
Creation Agent proposes `AgentSpec` definitions, deterministic
validators and a budgeted sandbox evaluate them, and a second person
publishes them as versioned workers executed by the existing
dispatcher/`JobWorker`. The Creation Agent never routes, publishes,
or executes client work at runtime. Threats specific to this plane:

- **Malicious creation text (injection at authoring time).** The
  plain-text request is untrusted data. It is policy-scanned
  (instruction-injection markers, secret-shaped patterns) *before*
  any LLM call, so hostile text rejects deterministically without
  spending tokens, and is delimited as data in the creation prompt.
  Controls: `application/agent_creation.py` pre-scan; tests in
  `test_agent_creation.py` (LLM asserted not called).
- **Malicious or foreign spec content from the model.** Model output
  is untrusted: tolerant parsing feeds the full deterministic
  validator pipeline (schema → allowlists → source existence →
  content policy → budget ceilings → evaluation coverage), failures
  return field-level reasons without echoing client values, and no
  field is silently repaired. A model-emitted `published` status is
  rejected — drafts stay drafts. Controls: `validate_agent_draft`;
  tests cover injection in prompt text, secret-shaped purpose,
  foreign sources, over-budget, oversized prompts.
- **Source-boundary escape.** Retrieval templates must declare
  sources at compile time, and every invocation must resolve to a
  declared source (explicit, spec-pinned, or the single declared
  default) or fail with the generic 422 — an agent can never widen
  into an unrestricted tenant-namespace search. Controls:
  `_resolve_source` + compile gates in `application/agents.py`;
  regression tests in `test_agent_compiler.py` (PR #73 review probes).
- **Sandbox abuse (cost exhaustion, evidence leakage).** Sandbox runs
  execute under a hard cumulative budget (min of agent caps and
  sandbox ceilings for tokens/calls/deadline) in an isolated registry
  that is evicted after the run; exhaustion stops the run with
  `budget_blocked` evidence. Evidence stores answer digests/lengths
  by default — raw answer text only under the existing opt-in payload
  policy. Controls: `application/agent_sandbox.py`; tests in
  `test_agent_sandbox.py`.
- **Approval bypass.** Publish/disable scopes are held only by
  owner/admin (`*`) in the MVP mapping; the lifecycle enforces
  creator ≠ approver at the publish transition, the sandbox gate
  requires a passed run for the exact version checksum before
  `pending_approval`, submit is creator-only, and the service layer
  re-checks scopes as defence in depth behind the API gates.
  Controls: `auth/store.py` scope mapping, `storage/agents.py`
  transition guards, `application/agent_publishing.py`; tests in
  `test_agent_scopes.py`, `test_agent_sandbox.py` (gate),
  `test_agent_publishing.py`, `test_agent_studio_api.py`.
- **Registry confusion / stale compiled entries.** Worker/pipeline
  names are tenant-qualified; dispatch is keyed by
  (verified tenant, name, version) with indistinguishable 404s for
  unknown vs foreign agents; versions are immutable (edits are new
  versions). Store-bound registries verify *published + current
  pointer* on every dispatch and lazily hydrate misses from the app
  DB, so cross-process disable/rollback take effect without trusting
  stale in-memory state. Controls: `application/agents.py`
  coherence/hydration, `application/agent_publishing.py` lifecycle;
  tests in `test_agent_compiler.py`, `test_agent_publishing.py`.
- **Residual (tracked):** `compile_agent` and direct registry
  execution remain trusted internal seams (like worker registration
  itself); `PromptSpec.text` is policy-scanned but not yet injected
  into template prompts at runtime; `model_tier`/guardrail
  consumption at publish is via re-validation only. None of these is
  reachable from Studio API/UI callers beyond their scope gates.

## Explicit non-claims

- **Not** an internet-facing multi-tenant SaaS. The supported shapes
  are the loopback demo profile and the single-host accelerator pilot
  profile behind whatever network controls the client provides.
- **Not** horizontally scaled today: the app DB (auth, jobs, telemetry)
  is a single SQLite file on a shared volume, and the demo profile's
  active-corpus manifest is a local file. Multi-host deployment needs
  shared transactional stores and gateway-level limiting.
- **Not** a response cache: no exact-match or semantic response
  caching ships (ADR 0002 parks it pending measured repeat rates).
- **No** per-tenant currency budgets and **no** model routing by
  task/tenant: token usage is measured into tenant telemetry, and one
  configured endpoint serves generator and critic.
- **No** availability or quality percentage claims: latency, critic,
  and repeat-rate numbers exist only as measured per pilot.
- **No** zero-retention promise from code: retention is whatever the
  chosen model endpoint, vector store, backups, and volume lifecycle
  are configured to be.
- **No** arbitrary code generation, connector/MCP workers, or
  reader-originated agents in the Studio (Milestone 12): published
  agents are declarative, allowlisted templates executed by trusted
  kernel handlers; connectors/MCP adapters and code-generating
  builders remain roadmap items behind separate approvals.

## Residual risks for reviewers

1. Corpus poisoning and indirect prompt injection (see above) — the
   pilot's document-approval process is the primary control.
2. Model-endpoint trust: prompts leave the host/container boundary to
   whatever is configured at `LOCAL_MODEL_BASE_URL`.
3. Single-host blast radius: app DB, metrics, and (accelerator)
   pgvector data on one host/volumes; backup discipline moves the risk,
   it does not remove it.
4. Local-model nondeterminism: critic verdicts and groundedness rates
   vary with model/quantisation; pin and re-measure per pilot.
5. Secrets in `.env` files on the operator workstation: git-ignored
   and excluded from build contexts, still the highest-value file on
   the machine.
