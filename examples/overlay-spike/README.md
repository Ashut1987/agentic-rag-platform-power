# Reference overlay spike (disposable)

Contract proof for Milestone 10 (Phase D), not a product. A fixture
overlay built entirely on kernel contracts:

- `sources.yaml` — two fixture sources (one enabled, one disabled),
  loaded via the kernel `SourceSpec` loader
- `overlay_spike/workers.py` — one site-specific fixture parser
  worker + one deterministic rules worker, registered as ordinary
  `WorkerSpec`s
- `overlay_spike/pipeline.py` — parser → rules pipeline compiled via
  the kernel pipeline compiler
- `overlay_spike/run.py` — composition root: load sources →
  register schedules → materialise due job → dispatcher routing by
  stake → spike pipeline → kernel ingestion stages
  (chunk/embed/upsert/activate) → kernel evaluation harness

The spike runs end to end in CI via
`tests/unit/test_overlay_spike.py` (fake embeddings/store; no LLM
workers are involved, so no model endpoint is needed). If the spike
needs a kernel edit, that edit is the milestone's real work and
lands as its own change — app behaviour itself must not fork the
kernel. The real overlay application lives in its own repository.
