# Sample evaluation report — synthetic demo corpus

- **Generated:** 2026-12-11
- **Source:** `feature/milestone-6` @ `6e93a4c` plus the Milestone 6 #6
  gate changes (expanded golden set, `--fail-under-recall`); the
  evaluation algorithm itself is unchanged since Milestone 3 PR-D.
- **Corpus:** the synthetic demo corpus under `data_source/`
  (employee handbook, IT security policy, NovaDesk release notes,
  quarterly business review, Project Orion initial/revised plans) —
  **no client data**.
- **Profile:** `bootstrap-general@v1` (k = 5)
- **Golden set:** `tests/fixtures/golden-set.json`, 30 questions, judged
  at document level (`expected_sources`).

## Results

| Metric | Value |
|---|---|
| Recall@5 | 1.000 |
| Candidate recall | 1.000 |
| MRR | 1.000 |
| nDCG@5 | 1.000 |
| Hit rate | 1.000 (30/30 questions) |
| Latency p50 | 47.5 ms |
| Latency p95 | 325.0 ms |
| Latency mean | 1,621 ms (dominated by first-query embedding-model warm-up) |

Method: the offline harness (`agentic-rag-evaluate`) runs each question
through `RetrievalService` only — embedding, vector search, rerank, no
LLM generation — so a sweep is fast and deterministic. Relevance is
document-level: a question hits when any final source is in its
`expected_sources` list.

## Caveats (read before quoting)

- This is a **6-document synthetic corpus**; a perfect score is the
  expected outcome and demonstrates the harness, profile wiring, and
  gate — not client-corpus quality. Client numbers exist only as
  measured per pilot against that client's golden set (≥30 questions),
  per the pilot-hardening plan's validation metrics.
- Latency is container-local retrieval latency on this workstation
  (pgvector + ONNX embeddings), excluding generation and network.
- Judge-by-document relevance is lenient: chunk-level precision is not
  measured by this report.

## Reproduce

```powershell
docker compose --env-file .env.accelerator-smoke -f deploy/compose.yaml --profile accelerator run --rm `
  -v "$PWD/tests/fixtures:/fixtures:ro" -v "$PWD/eval-out:/evalout" `
  api agentic-rag-evaluate --golden-file /fixtures/golden-set.json `
  --output /evalout/report.json --fail-under-recall 0.8
```

`--fail-under-recall 0.8` exits 1 when Recall@k drops below 0.8, which
is how the CI/nightly gate consumes this harness.
