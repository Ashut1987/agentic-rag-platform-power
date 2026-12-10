# Golden-set fixtures (Milestone 6 #6)

- `../golden-set.json` — the default (general) archetype gate set:
  **30 questions** over the synthetic demo corpus in `data_source/`.
  This is the set the CI/nightly evaluation gate runs with
  `--fail-under-recall`.
- `legal-regulatory-seed.json`, `manuals-procedures-seed.json`,
  `support-kb-seed.json` — **seed sets (10–15 questions each)** for the
  other corpus archetypes the profiler can detect. Each question is
  labelled as a seed pending a representative corpus for that
  archetype; they validate set structure and exact-term/policy
  retrieval behaviour on the demo corpus today, and grow per pilot
  as real archetype corpora are onboarded.
- Research and code archetype seed sets are deferred: the repository
  has no representative research/code corpus to label honestly yet.
  Add them alongside the first pilot corpus of that type rather than
  fabricating labels.

Every question is answered by the synthetic demo corpus only.
Expected sources are document-level paths relative to `data_source/`.
