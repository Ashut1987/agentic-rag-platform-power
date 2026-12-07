# Code review: `fix/compose-ui-healthcheck`

| Field | Value |
| --- | --- |
| Branch | `fix/compose-ui-healthcheck` |
| Head commit | `c4c2221` |
| Review date | 2026-12-07 |
| Scope | API, task workflows, retrieval graph, ingestion, telemetry, UI, Compose, Dockerfile, demo script, tests |
| Method | Static review; the environment had no Python runtime, so the test suite was not executed |

> **Remediation status:** Phase 1 targets and measurable acceptance criteria are
> defined in
> [`docs/architecture/remediation-goals.md`](architecture/remediation-goals.md).
> Phase 1 covers H1–H6, M1, M4, and M5. The remaining findings are backlog.

## Summary

The application is an API-first document assistant with a bounded workflow
registry. It supports retrieval-grounded answers, structured extraction, and
two-source comparison while reusing one OpenAI-compatible local model endpoint.
The overall boundaries are clear, the task contracts are typed, and the
ingestion promotion pattern is sound.

The main risks are in workflow semantics, timeout budgeting, ingestion identity,
and readiness reporting:

1. `compare` ignores the graph's rejected state and runs unnecessary full RAG
   passes.
2. The configured request timeout is smaller than the graph's worst-case runtime.
3. `extract` uses an instruction as the retrieval query and parses an
   answer-oriented generation as JSON.
4. Global content deduplication and corpus-global chunk indexes make exact
   source comparison and citations inconsistent.
5. The Pinecone index dimension is hardcoded to the default embedding model.

The branch-specific UI healthcheck change is correct: Streamlit is probed at
`/_stcore/health`, and `scripts/start-demo.ps1` checks the same endpoint. The
remaining healthcheck gap is that the API container is probed with `/health`
(liveness) rather than `/ready` (dependency readiness).

## Application flow

### Top-level topology

```mermaid
flowchart TB
    subgraph Clients
        UI["Streamlit UI<br/>127.0.0.1:8501"]
        CLIENT["HTTP / API clients"]
    end

    subgraph Gateway["FastAPI gateway :8000"]
        MW["Metrics middleware<br/>X-Request-ID + SQLite write"]
        HEALTH["GET /health<br/>GET /ready"]
        QUERY["POST /api/v1/query"]
        TASKS["POST /api/v1/tasks"]
        MON["GET /api/v1/monitoring/summary<br/>POST /api/v1/monitoring/ratings"]
        REG["TaskWorkflowRegistry<br/>retrieve_answer | extract | compare"]
        GRAPH["LangGraph executor"]
    end

    subgraph External
        LLM["llama-server<br/>OpenAI-compatible /v1"]
        EMB["HuggingFace embeddings<br/>all-MiniLM-L6-v2"]
        PC[("Pinecone index")]
        DB[("SQLite telemetry")]
        MANIFEST["active_namespace.json"]
    end

    INGEST["CLI: agentic-rag-ingest"] --> EMB
    INGEST --> PC
    INGEST --> MANIFEST

    UI --> QUERY
    UI --> MON
    CLIENT --> TASKS
    QUERY --> GRAPH
    TASKS --> REG
    REG --> GRAPH
    REG --> LLM
    GRAPH --> EMB
    GRAPH --> PC
    GRAPH --> MANIFEST
    GRAPH --> LLM
    QUERY --> MW
    TASKS --> MW
    MW --> DB
    HEALTH --> PC
    HEALTH --> LLM
```

### Query endpoint and LangGraph state machine

```mermaid
flowchart TD
    S(["POST /api/v1/query"]) --> IR["intent_routing<br/>sub_queries = [query], loop_count = 0"]
    IR --> RET["retrieval<br/>embed sub-query<br/>Pinecone top_k = 8<br/>optional document_type/source filter"]
    RET --> RR["rerank<br/>cosine + 0.25 * lexical overlap<br/>keep top 5"]
    RR --> GEN["generator<br/>answer using only context"]
    GEN --> CRIT["critic<br/>JSON verdict: groundedness, relevance,<br/>insufficient_evidence, unsupported_claims"]
    CRIT -->|valid| OK(["200 QueryResponse<br/>generation + deduplicated sources"])
    CRIT -->|invalid and loop_count < MAX_QUERY_REWRITES| RW["rewrite<br/>new sub-query from evidence gaps<br/>loop_count += 1"]
    RW --> RET
    CRIT -->|invalid and loops exhausted| REJ["reject<br/>insufficient-evidence message<br/>rejected = true"]
    REJ --> OK2(["200 QueryResponse<br/>rejected=true, no sources"])
```

### Typed task endpoint

```mermaid
flowchart TD
    REQ(["POST /api/v1/tasks"]) --> VAL["Pydantic discriminated union<br/>validate task_type + schema"]
    VAL -->|retrieve_answer| R1["invoke LangGraph"]
    R1 --> R2["if rejected: chunks = []<br/>build citations"]
    R2 --> RESP

    VAL -->|extract| E1["build instruction-as-query"]
    E1 --> E2["invoke LangGraph<br/>retrieval + generation + critic"]
    E2 --> E3{"rejected or no chunks?"}
    E3 -->|yes| E4["all fields null<br/>warning: insufficient evidence"]
    E3 -->|no| E5["parse generation as JSON<br/>validate schema and exact fields"]
    E5 --> RESP
    E4 --> RESP

    VAL -->|compare| C1["for each of the 2 sources:<br/>invoke LangGraph with source filter"]
    C1 --> C2["collect reranked chunks<br/>rejected flag ignored"]
    C2 --> C3["generator: JSON comparison"]
    C3 --> C4["critic: grounded / relevant"]
    C4 -->|fail| C5["502 TaskExecutionError"]
    C4 -->|pass| C6["CompareResult"]
    C6 --> RESP

    RESP["TaskResponse<br/>status=completed<br/>result + sources + optional markdown"] --> OUT(["200 response"])
```

### Ingestion and corpus promotion

```mermaid
flowchart TD
    A["agentic-rag-ingest"] --> B["scan DATA_DIR<br/>.txt / .pdf / .docx"]
    B --> C["extract text<br/>doc_id = hash(relative path)<br/>doc_version = hash(content)"]
    C --> D["dedupe identical content globally"]
    D --> E["RecursiveCharacterTextSplitter<br/>1000 chars / 200 overlap"]
    E --> F["embed each chunk"]
    F --> G{"index exists?"}
    G -->|no| H["create 384-dim cosine index"]
    G -->|yes| I["use existing index"]
    H --> J["upsert batches of 100<br/>into staging namespace"]
    I --> J
    J --> K["poll namespace until<br/>vector_count == uploaded count"]
    K -->|timeout| L["fail; previous namespace stays active"]
    K -->|match| M["atomic replace<br/>active_namespace.json"]
    M --> N["subsequent queries use new namespace"]
```

## Strengths

- Clear separation: HTTP transport (`api.py`), contracts
  (`domain/tasks.py`), orchestration (`application/workflows.py`), retrieval
  (`retrieval/graph.py`), ingestion, and storage.
- The workflow registry is bounded and explicit; there is no unbounded
  autonomous agent creation.
- Task contracts are discriminated and strict (`extra="forbid"`), and model
  output is schema-checked with fail-closed behavior.
- Critic parsing fails closed; malformed verdicts cannot accidentally pass.
- Staged Pinecone namespaces with vector-count validation before atomic
  manifest promotion is a solid ingestion pattern.
- Telemetry stores metadata only, not prompts or responses; tests assert that.
- The Compose setup is hardened: non-root, read-only root filesystem, dropped
  capabilities, `no-new-privileges`, and loopback-only ports.
- The UI healthcheck in this branch is correct: Streamlit's health endpoint is
  `/_stcore/health`, and the demo script checks the same path.

## Findings

### High priority

#### H1. `compare` ignores the graph's rejected state and performs unnecessary full RAG runs

**Location:** `src/agentic_rag_platform/application/workflows.py:268-294`

Every source invokes the full graph (`retrieval → rerank → generation →
critic`, possibly `rewrite`), but only `reranked_documents` is used. Unlike
`retrieve_answer` and `extract`, it calls `_chunks(state)` without checking
`state.get("rejected")`; the reject node does not clear `reranked_documents`,
so evidence the graph already judged insufficient can still be used.

**Fix:** add a retrieval-only executor or graph mode, or explicitly decide
whether rejected evidence is acceptable. Run generation and critic only once
for the final comparison.

#### H2. The request timeout is smaller than the graph's worst-case runtime

**Location:** `src/agentic_rag_platform/api.py:39,236-241`,
`src/agentic_rag_platform/retrieval/graph.py:118-131,236-246`

With defaults, one `retrieve_answer` graph can take approximately:

```text
generation 60s + critic 15s + rewrite generation 60s
+ generation 60s + critic 15s ≈ 210s worst case
```

The API request timeout is **120s**. `compare` is worse: two full graph runs
plus comparison generation and critic. Legitimate slow local-model requests
will return `504`.

**Fix:** budget the request timeout around the actual step chain, lower
per-LLM timeouts, or enforce a deadline per step.

#### H3. `extract` uses the extraction instruction as the retrieval query and treats the answer as JSON

**Location:** `src/agentic_rag_platform/application/workflows.py:231-259`

The retrieval embedding is built from the whole "Extract the requested
fields…" instruction, not just the user's query, which degrades retrieval. The
generation prompt is answer-oriented, yet the result is parsed as JSON. The
critic may also reject the extraction, producing a `200` with all fields
`null` and a warning.

**Fix:** separate `retrieval_query` from `generation_prompt`; use a dedicated
extraction prompt without the general answer/critic path, or use explicit
retrieval-only calls.

#### H4. Global content deduplication breaks comparisons of identical sources; chunk indexes are corpus-global

**Location:** `src/agentic_rag_platform/ingestion/service.py:53-69,72-99`

`load_documents()` deduplicates by content hash across the entire corpus. If
two source paths contain identical text, only the first is indexed. A later
`compare` of those two exact sources returns `422` ("No indexed evidence…").
Also, `_make_vectors()` enumerates all chunks globally, so `chunk_index` is not
document-relative; citations shift when new documents are added and "chunk 5"
is misleading.

**Fix:** deduplicate per source, or retain source aliases; compute
`chunk_index` per document.

#### H5. Index dimension is hardcoded to 384

**Location:** `src/agentic_rag_platform/ingestion/service.py:172-178`

`create_index(dimension=384)` is coupled to `all-MiniLM-L6-v2`. Changing
`EMBEDDING_MODEL` to a different dimension will fail or silently mismatch at
query time.

**Fix:** derive the dimension from the embedding model or validate it against
existing index metadata before upserting.

#### H6. Index creation is not awaited before the first upsert

**Location:** `src/agentic_rag_platform/ingestion/service.py:171-185`

Pinecone index creation is asynchronous. The code immediately calls
`index.upsert(...)` after `create_index(...)`; on a fresh account the first
upsert can fail while the index is still initializing.

**Fix:** poll `describe_index` until status is ready before upserting.

### Medium priority

#### M1. Telemetry write failures can fail an otherwise successful request

**Location:** `src/agentic_rag_platform/api.py:80-105`

`record_request()` is awaited without local error handling. If SQLite is
locked or the volume is unavailable, a successful query can become a `500`,
and an exception path can mask the original error.

**Fix:** wrap telemetry writes in `try/except`, log, and continue.

#### M2. "Retrieved chunks" means different things on different routes

**Location:** `src/agentic_rag_platform/api.py:186-188,248-249`

The query endpoint records `len(reranked_documents)` even when the response is
rejected; the task endpoint records `len(response.sources)`, which is
deduplicated citations, not chunks. Dashboard averages are therefore not
comparable across routes.

**Fix:** record separate `retrieved_chunk_count` and `citation_count`
consistently.

#### M3. Task critic outcomes are not recorded

**Location:** `src/agentic_rag_platform/api.py:248-249`,
`src/agentic_rag_platform/application/workflows.py:326-333`

`critic_passed` is only set by the legacy query endpoint. The `compare`
workflow runs a critic, but its result never reaches the dashboard.

**Fix:** include a critic signal in `TaskResponse` or set
`request.state.critic_passed` from the workflow.

#### M4. Compose API healthcheck is liveness only, not readiness

**Location:** `deploy/compose.yaml:45-54,73-75`,
`src/agentic_rag_platform/api.py:147-161`

The API healthcheck hits `/health`, which always returns `ok`. The UI's
`depends_on: service_healthy` can therefore start while Pinecone, the model
endpoint, or the active corpus is unavailable. `/ready` is the
dependency-aware endpoint.

**Fix:** use `/ready` for the dependency gate or make the UI tolerate a
not-ready API. Consider checking the active namespace manifest in readiness
too; `graph.py:287-311` only checks Pinecone and the model.

#### M5. The legacy query schema duplicates and loosens task validation

**Location:** `src/agentic_rag_platform/api.py:110-131` vs
`src/agentic_rag_platform/domain/tasks.py:21-46`

`QueryRequest` duplicates the validators and does not set `extra="forbid"`, so
unknown fields are silently ignored, while task models reject them. The two
schemas can drift.

**Fix:** reuse the domain model or align configuration.

#### M6. Telemetry retention and recent-request query scale poorly

**Location:** `src/agentic_rag_platform/storage/request_metrics.py:28-55,115-134,197-214`

The 90-day prune runs only at startup, so a long-running instance can exceed
retention indefinitely. The dashboard query fetches every row in the period
and only slices `recent_requests` afterward.

**Fix:** schedule periodic pruning and add a SQL `LIMIT` for recent rows.
SQLite on a shared or network volume is also unsuitable for multi-replica
deployment; document that clearly.

#### M7. Ingestion embeds one chunk at a time with `embed_query`

**Location:** `src/agentic_rag_platform/ingestion/service.py:72-99`

This is slower than necessary and uses the query-oriented embedding method for
documents.

**Fix:** use `embed_documents()` in batches.

#### M8. Heavy model initialization at API startup

**Location:** `src/agentic_rag_platform/retrieval/graph.py:100-132`,
`src/agentic_rag_platform/api.py:32-40`

`HuggingFaceEmbeddings` is constructed during lifespan. On a cold
`embedding-cache` volume, the first boot may download the model and exceed
Compose's 30-second `start_period`, causing health flaps.

**Fix:** pre-download during image build or increase `start_period`; consider
lazy initialization.

#### M9. Registry steps are documentation, not enforcement

**Location:** `src/agentic_rag_platform/application/workflows.py:343-377`

`WorkflowStep` metadata is stored but never used to execute or validate
handlers. `compare` declares `retrieve_sources` as `HYBRID`, but that step
actually runs LLM generation and critic.

**Fix:** either enforce the declared step modes or simplify/rename the
metadata.

#### M10. Monitoring endpoints are unauthenticated

**Location:** `src/agentic_rag_platform/api.py:220-229`

Fine for loopback-only Compose, but must be protected before exposure. This is
consistent with the README's "future work" note.

### Low priority / nits

#### L1. Hardcoded personal branding in the UI

**Location:** `src/agentic_rag_platform/ui.py:10-12,140`

Parameterize the title and prompt if the UI is reused outside this portfolio.

#### L2. Only the latest assistant message can be rated

**Location:** `src/agentic_rag_platform/ui.py:92-121`

The loop returns after the first assistant message with a request ID, so older
unrated answers cannot receive feedback.

#### L3. `ui.py` does not load `.env`

**Location:** `src/agentic_rag_platform/ui.py:1-17`

Custom `API_URL` and `MONITORING_API_URL` values in `.env` are ignored when
running `streamlit run` locally. Load `dotenv` explicitly.

#### L4. `start-demo.ps1` can leave `llama-server` running on failure

**Location:** `scripts/start-demo.ps1:153-176,249-256`

The `finally` block restores the environment but does not stop a model server
started earlier in the script. Add cleanup on failure or print the PID in the
error path.

#### L5. Dockerfile healthcheck hardcodes port 8000

**Location:** `Dockerfile:32-33`

If `API_PORT` changes, the standalone container healthcheck is wrong.

#### L6. Compare Markdown omits per-source values

**Location:** `src/agentic_rag_platform/application/workflows.py:181-183`

The rendered Markdown includes only criterion and analysis, not the `values`
map.

#### L7. Rerank still uses the original query after rewrite

**Location:** `src/agentic_rag_platform/retrieval/graph.py:184`

The rewrite only changes the embedding query, not lexical reranking.

#### L8. Logs are not correlated with `X-Request-ID`

**Location:** `src/agentic_rag_platform/api.py:68-106`

The request ID is generated but logger calls do not include it. Add it to log
records for tracing.

#### L9. `.env.example` does not document `MONITORING_API_URL`

**Location:** `.env.example:13`

The UI supports it, but only `API_URL` is shown.

## Security notes

- No authentication or tenant isolation on any endpoint; acceptable only for
  the loopback Compose POC.
- Ingested document content is inserted into prompts, so indirect prompt
  injection is a real risk; the critic reduces but does not eliminate it.
- `LOCAL_MODEL_API_KEY` defaults to `local-token-bypass`; fine for local-only
  use, but do not reuse that default outside the POC.
- Telemetry is metadata-only and uses parameterized SQL.
- Container hardening in Compose is solid.

## Test gaps

The current tests cover the happy paths for retrieval, extraction, comparison,
staged namespace promotion, and telemetry aggregation. Missing coverage
includes:

- `compare` when the underlying graph rejects the evidence.
- Invalid or unexpected JSON from the comparison model.
- Telemetry write failure during a request.
- Retention pruning and large recent-request queries.
- `/ready` behavior when the active corpus is missing.
- Embedding dimension mismatch during ingestion.
- UI feedback and monitoring error paths.

## Recommended next steps

1. Fix H1–H6 first: comparison/extraction correctness, timeout budgeting, and
   ingestion identity.
2. Add negative tests for the workflows and telemetry paths.
3. Switch the Compose dependency gate to `/ready`, or explicitly document why
   liveness is preferred.
4. Run `python -m pytest`, Ruff, and Bandit in CI after the changes.
