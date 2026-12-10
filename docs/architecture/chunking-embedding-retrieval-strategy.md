# Chunking, embedding, and retrieval strategy

Status: proposed design, 8 December 2026 · Implemented incrementally
starting with the platform-kernel ports (Milestone 3). PR-A (profiles,
chunkers, registry, profile-driven ingestion/retrieval wiring) and PR-B
(RetrievalService extraction) are implemented on
`feature/platform-kernel-ports`, as is PR-C core (reranker port +
cross-encoder, hybrid RRF fusion, pgvector adapter, BGE-M3 option),
as is PR-D core (offline golden-set evaluation harness in
`evaluation/`), including candidate-pool parent expansion and a live
pgvector integration test (`tests/integration/`).

## Thesis

There is no universal chunk size, embedding model, or retrieval
configuration. The right choices depend on document structure,
question types, language, corpus scale, and latency/cost budgets —
and they differ per corpus, sometimes per document class within one
corpus. The platform therefore treats chunking + embedding + retrieval
as a versioned, per-corpus **Retrieval Profile**, selected from
measurable corpus/question characteristics and confirmed by offline
evaluation, instead of one global default baked into ingestion and
graph code.

The former POC defaults illustrate why a fixed global default is not
enough: ingestion split every document with a fixed 1000-character /
200-overlap recursive splitter and embedded with `all-MiniLM-L6-v2`,
whose 256-token input limit silently truncates longer chunks; retrieval
always fetched top-8 dense matches and lexically reranked to top-5.
Adequate for two small demo documents, wrong as a platform assumption.
The shipped replacement default is `bootstrap-general` (PR-A).

## The deciding factors

| Factor | What to look at | How it moves the choice |
| --- | --- | --- |
| Document structure | Narrative prose, legal hierarchy, tables/forms, code, slides, FAQs | Structure-aware splitting (headings, clauses, articles) beats fixed-size whenever structure exists; tables must never be split mid-row |
| Question types | Exact lookups ("regulation 34(2)…") vs. synthesis/comparison vs. exploration | Lookups want small precise chunks + keyword search; synthesis wants larger parent context and more candidates |
| Chunk size economics | Embedding dilution vs. context completeness | Too small: fragmented evidence, more chunks to embed/store, noisy neighbours. Too large: one vector must represent many ideas (worse ranking), more tokens sent to the LLM per answer |
| Overlap | Cross-boundary continuity vs. duplication cost | 10–20% overlap is a sane prose default; hierarchy-aware splitting needs little or none because boundaries are semantic |
| Embedding model | Max input tokens, dimension, symmetry (query/passage asymmetry, instruction prefixes), languages, domain vocabulary, speed/cost, licence | A 256-token model caps usable chunk size; an 8k-token multilingual model (BGE-M3) allows clause/section-sized chunks and Hindi queries; asymmetric models need query/passage prefixes configured |
| Corpus scale & churn | Chunk count, index type (HNSW params), re-embedding cost on model change | Small corpora forgive brute-force/ivf settings; at 100k+ chunks filtered ANN recall must be measured; model swaps re-embed everything — profile versioning isolates the cost |
| Language | Query language vs. document language, script (Devanagari), mixed legal English with Indian terms | Multilingual embeddings; keyword tokenization per language (English FTS config will not serve Hindi); exact-term matching (clause numbers, acronyms like DSM) needs a keyword leg regardless |
| Latency & cost budget | Query embedding time, ANN time, reranker cost (cross-encoder over top-N), context tokens sent to the LLM | Reranking is usually the best latency-for-accuracy trade in the pipeline; context tokens dominate hosted-LLM cost — chunk size × top-k is a budget decision |
| Citation granularity | Must every claim point at a clause/section/page? | Legal/regulatory corpora need clause-sized chunks with parent sections for context; prose QA can cite paragraph-sized chunks |

## Corpus archetypes (starting presets, to be confirmed by eval)

| Archetype | Chunking | Embedding | Retrieval |
| --- | --- | --- | --- |
| Legal / regulatory (e.g. India Power) | Hierarchy-aware: clause/sub-regulation chunks (300–800 tokens), parent section retained, breadcrumbs; tables intact | BGE-M3 (1024-dim, multilingual, 8k context) | Filtered hybrid: dense + keyword → RRF → BGE reranker → parent expansion; score threshold → refuse |
| Support KB / FAQ | Recursive 400–600 tokens, ~15% overlap by heading | Small multilingual (MiniLM/E5-small class) | Dense top-20 → rerank → top-5; keyword leg optional |
| Manuals & procedures | Heading/step-aware, keep step sequences and tables | BGE-small/MiniLM class | Dense + keyword; larger parents for how-to synthesis |
| Research papers | Section-based (abstract/intro/methods/results), 600–1,200 tokens | BGE-M3 or domain model | Dense + rerank; citations at section/page level |
| Code / API docs | Symbol-aware (function/class units) | Code embedding model | Keyword-heavy hybrid; exact identifier match first |

Presets are starting points for the evaluation sweep, not defaults to
believe without measurement.

## How a profile is chosen (process)

1. **Profile the corpus:** document classes, average length, structure
   signals (headings/clauses/tables), scanned share, languages.
2. **Classify the questions:** from logs and the golden set — lookup vs.
   synthesis mix, exact-term density, cross-jurisdiction/date filters.
3. **Start from the nearest archetype preset.**
4. **Sweep offline:** small grid (chunk size × overlap × top-k ×
   rerank on/off) on the golden set; measure Recall@k, MRR/nDCG,
   citation accuracy, p50/p95 latency, and cost/question.
5. **Lock the winner as a versioned profile** attached to the corpus
   version; re-run the sweep on corpus drift, model changes, or
   question-mix shifts. Profile name/version is stamped on every
   vector and span so quality regressions are attributable.

## Implementation plan

### PR-A — profiles and chunkers (shipped default: `bootstrap-general`)
- `RetrievalProfile` config models (chunking, embedding, retrieval
  sections) with validation; file-based profile registry
  (`config/retrieval-profiles.yaml`) validated at startup, env selects
  the default profile. The shipped optimized default is
  `bootstrap-general` (token-aware recursive 384/48, multilingual-e5-small,
  dense candidate-20 → lexical final-5); the former char-sized/MiniLM POC
  behaviour is retired as a shipped profile.
- `Chunker` port with strategies: `RecursiveChunker` (current),
  `StructureAwareChunker` (heading/hierarchy boundaries, parent-child
  units with breadcrumbs). Chunk metadata gains `parent_id`,
  `retrieval_profile`, `chunking_strategy`.
- Unit tests per strategy on representative samples (prose, legal
  hierarchy, tables).

### PR-B — retrieval service extraction
- Move retrieval+rerank out of the LangGraph nodes into a
  `RetrievalService` consuming `VectorStore`, `EmbeddingProvider`, and
  the active `RetrievalProfile` (candidate/final k, filters, parent
  expansion, threshold). Graph nodes call the service; spans carry
  `retrieval.profile` / `chunking.strategy` attributes.
- Ingestion and query paths must agree on the profile: vectors are
  stamped with the profile that produced them, and a corpus is only
  queried with its own embedding profile (enforced at startup via the
  existing dimension validation, extended with profile checks).

### PR-C — hybrid retrieval and reranking (with the pgvector adapter)
- `VectorStore` gains an optional keyword leg; the service fuses
  dense + keyword with reciprocal-rank fusion when the store supports
  it, falling back to dense-only otherwise.
- `RerankerProvider` port: lexical baseline (current) and a
  cross-encoder adapter (BGE reranker); profile decides on/off and N.
- Parent expansion in the service: replace winning chunks by deduped
  parent sections before generation, bounded by a context-token budget.

### PR-D — evaluation sweep
- Golden-set harness (platform Stage F): runs a profile grid against a
  labelled question set, reports retrieval/citation/latency/cost
  metrics, and records the chosen profile per corpus. The demo corpus
  gets a starter golden set (Orion documents) so chunk-size choices
  (e.g. 500 vs. 1000 chars) are evidenced, not guessed.

### Explicit non-goals (for now)
- Per-query dynamic chunking or learned profile selection (the planner
  may *select* among registered profiles later, under eval gates).
- Multi-vector/ColBERT indexes; evaluated only if single-vector
  recall@k plateaus below target on a measured golden set.
- Auto-tuning in production; sweeps stay offline and human-approved.
