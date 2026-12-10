"""Rules-based strategy selector + advisory CLI (accelerator MVP).

Deterministic rules over the corpus fingerprint and the structured
client requirement. Explicit client inputs win over recommendations;
unset dials inherit bootstrap-general (plan section 10 precedence).
The output is advisory: a human approves the profile delta and the
evaluation harness (PR-D) validates it before promotion.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import yaml
from dotenv import load_dotenv

from ..config import load_settings
from ..domain.profiles import RERANKER_CATALOG, bootstrap_general_profile
from .fingerprint import profile_data_dir
from .models import ClientRequirement, CorpusFingerprint, Recommendation

load_dotenv()

# Signal thresholds (documented heuristics, tuned on representative corpora).
_HEADING_RATIO_STRUCTURED = 0.08
_CLAUSE_DENSITY_LEGAL = 2.0  # clauses per 1,000 tokens
_CODE_RATIO_CODE = 0.15
_RESEARCH_AVG_TOKENS = 2500
_SUPPORT_AVG_TOKENS = 900


def _detect_archetype(fp: CorpusFingerprint, requirement: ClientRequirement) -> str:
    if fp.code_line_ratio >= _CODE_RATIO_CODE:
        return "code"
    if fp.clause_density_per_1k_tokens >= _CLAUSE_DENSITY_LEGAL or (
        requirement.citation_granularity == "clause" and fp.heading_ratio >= 0.05
    ):
        return "legal-regulatory"
    if fp.avg_doc_tokens >= _RESEARCH_AVG_TOKENS and fp.heading_ratio >= 0.03:
        return "research"
    if fp.heading_ratio >= _HEADING_RATIO_STRUCTURED:
        return "manuals"
    if fp.avg_doc_tokens <= _SUPPORT_AVG_TOKENS and fp.document_count > 0:
        return "support-kb"
    return "general-prose"


def _diff_overrides(candidate: Dict[str, Any], base: Dict[str, Any]) -> Dict[str, Any]:
    overrides: Dict[str, Any] = {}
    for key, value in candidate.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            nested = _diff_overrides(value, base[key])
            if nested:
                overrides[key] = nested
        elif value != base.get(key):
            overrides[key] = value
    return overrides


def recommend_profile(
    fingerprint: CorpusFingerprint, requirement: ClientRequirement
) -> Recommendation:
    bootstrap = bootstrap_general_profile()
    spec: Dict[str, Any] = bootstrap.model_dump()
    rationale: List[str] = []
    warnings: List[str] = []

    archetype = _detect_archetype(fingerprint, requirement)
    rationale.append(
        f"archetype={archetype} (avg_doc_tokens={fingerprint.avg_doc_tokens:.0f}, "
        f"heading_ratio={fingerprint.heading_ratio:.2f}, "
        f"clause_density={fingerprint.clause_density_per_1k_tokens:.1f}/1k tokens)"
    )

    # --- chunking -------------------------------------------------------
    structured = archetype in {"legal-regulatory", "manuals", "research"} or (
        fingerprint.heading_ratio >= _HEADING_RATIO_STRUCTURED
    )
    if structured:
        spec["chunking"]["strategy"] = "structure-aware"
        rationale.append("heading/clause structure detected -> structure-aware chunking")
    if archetype in {"legal-regulatory", "research"} or (
        requirement.citation_granularity == "clause"
    ):
        spec["chunking"]["chunk_size"] = 512
        spec["chunking"]["overlap"] = 64
        rationale.append("clause/section citation granularity -> 512-token chunks")
    elif archetype == "code":
        spec["chunking"]["chunk_size"] = 256
        spec["chunking"]["overlap"] = 32
        rationale.append("code-like corpus -> 256-token chunks for symbol precision")

    # --- embedding ------------------------------------------------------
    non_english = {lang.lower() for lang in requirement.query_languages} - {"en", "english"}
    if fingerprint.dominant_language_hint not in ("en", "other"):
        non_english.add(fingerprint.dominant_language_hint)
    if requirement.quality_priority == "quality" and requirement.hardware_class in ("gpu", "api"):
        spec["embedding"] = {"model": "BAAI/bge-m3"}
        rationale.append("quality priority on GPU/API hardware -> BGE-M3 embeddings")
        warnings.append(
            "BGE-M3 is large (2.2GB download, 1024-dim): expect slower first "
            "load and a full re-embed of the corpus."
        )
    elif non_english:
        rationale.append(
            f"non-English language signal {sorted(non_english)} -> multilingual "
            "e5-small default retained"
        )

    # --- retrieval shape --------------------------------------------------
    if requirement.exact_term_importance == "high":
        spec["retrieval"]["mode"] = "hybrid"
        spec["retrieval"]["candidate_k"] = 40
        rationale.append("exact-term lookups are important -> hybrid dense+keyword, candidate_k=40")
        if requirement.store_backend != "pgvector":
            warnings.append(
                "Hybrid mode needs the pgvector keyword leg "
                "(VECTOR_STORE=pgvector); Pinecone deployments fall back to dense-only."
            )
    elif requirement.exact_term_importance == "low":
        spec["retrieval"]["candidate_k"] = 8
        rationale.append("exact-term lookups unimportant -> candidate_k=8 (cheaper)")

    if requirement.question_mix in ("synthesis", "mixed") and archetype == "legal-regulatory":
        rationale.append(
            "synthesis over legal corpus -> parent expansion applies (structure-aware)"
        )

    # --- reranking --------------------------------------------------------
    tight_latency = requirement.latency_sla_ms is not None and requirement.latency_sla_ms < 1000
    if requirement.quality_priority == "quality" and not tight_latency:
        if requirement.hardware_class in ("gpu", "api"):
            spec["reranking"] = {
                "strategy": "cross-encoder",
                "model": "BAAI/bge-reranker-v2-m3",
                "candidate_n": 40,
            }
            rationale.append("quality priority -> BGE cross-encoder reranking (candidate_n=40)")
            if RERANKER_CATALOG["BAAI/bge-reranker-v2-m3"].backend != "onnx":
                warnings.append(
                    "bge-reranker-v2-m3 uses the sentence-transformers backend, "
                    "which is not in the slim Docker API image: prefer "
                    "bge-reranker-base (ONNX) for Docker deployments, or run "
                    "locally with full requirements.txt."
                )
        else:
            warnings.append(
                "Quality priority on CPU hardware: cross-encoder reranking "
                "deferred (multi-second latency); lexical reranking retained."
            )
    if tight_latency:
        rationale.append(
            f"latency SLA {requirement.latency_sla_ms}ms is tight -> lexical reranking"
        )

    if requirement.citation_granularity == "clause":
        warnings.append(
            "Score thresholds are not portable across embedding models: "
            "calibrate refusal thresholds with the evaluation sweep, not by fiat."
        )

    overrides = _diff_overrides(spec, bootstrap.model_dump())
    if archetype != bootstrap.archetype:
        overrides["archetype"] = archetype

    chunk_size = int(spec["chunking"]["chunk_size"])
    overlap = int(spec["chunking"]["overlap"])
    denom = max(1, chunk_size - overlap)
    estimated_chunks = (
        max(1, -(-fingerprint.approx_total_tokens // denom))
        if fingerprint.approx_total_tokens
        else 0
    )

    return Recommendation(
        archetype=archetype,
        overrides=overrides,
        rationale=rationale,
        warnings=warnings,
        estimated_chunks=estimated_chunks,
        estimated_tokens=fingerprint.approx_total_tokens,
    )


def build_report_markdown(
    fingerprint: CorpusFingerprint,
    requirement: ClientRequirement,
    recommendation: Recommendation,
) -> str:
    lines = [
        "# Retrieval profile recommendation (advisory)",
        "",
        "> Advisory only: a human approves the delta below, and the evaluation",
        "> harness (`agentic-rag-evaluate`) validates it before promotion.",
        "",
        "## Corpus fingerprint",
        "",
        f"- documents: {fingerprint.document_count}",
        f"- approx tokens: {fingerprint.approx_total_tokens} "
        f"(avg/doc {fingerprint.avg_doc_tokens:.0f}, p95 {fingerprint.p95_doc_tokens:.0f})",
        f"- heading ratio: {fingerprint.heading_ratio:.2f}; "
        f"clauses/1k tokens: {fingerprint.clause_density_per_1k_tokens:.1f}; "
        f"tables: {fingerprint.table_line_ratio:.2f}; code: {fingerprint.code_line_ratio:.2f}",
        f"- duplicate rate: {fingerprint.duplicate_rate:.2f}; "
        f"dominant language hint: {fingerprint.dominant_language_hint} "
        f"({fingerprint.script_shares})",
        "",
        "## Recommendation",
        "",
        f"- archetype: **{recommendation.archetype}**",
        f"- base profile: `{recommendation.base_profile}` "
        f"(estimated chunks: {recommendation.estimated_chunks})",
        "",
        "### Rationale",
        "",
        *[f"- {item}" for item in recommendation.rationale],
    ]
    if recommendation.warnings:
        lines += ["", "### Warnings", "", *[f"- ⚠ {item}" for item in recommendation.warnings]]
    lines += [
        "",
        "### Profile delta (client registry entry)",
        "",
        "```yaml",
        "profiles:",
        "  client-profile:",
        "    extends: bootstrap-general",
    ]
    if recommendation.overrides:
        for key, value in recommendation.overrides.items():
            lines.append(f"    {key}: {json.dumps(value)}")
    else:
        lines.append("    # no overrides: bootstrap-general defaults apply as-is")
    lines += ["```", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fingerprint a corpus and recommend retrieval-profile dials (advisory)."
    )
    parser.add_argument(
        "--data-dir", default=None, help="Documents directory (default: DATA_DIR setting)"
    )
    parser.add_argument("--requirement", default=None, help="Client requirement YAML/JSON file")
    parser.add_argument("--output", default=None, help="Write the markdown report to this path")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON instead")
    args = parser.parse_args()

    settings = load_settings()
    data_dir = Path(args.data_dir) if args.data_dir else settings.data_dir
    requirement = ClientRequirement()
    if args.requirement:
        raw = Path(args.requirement).read_text(encoding="utf-8")
        payload = (
            yaml.safe_load(raw) if args.requirement.endswith((".yaml", ".yml")) else json.loads(raw)
        )
        requirement = ClientRequirement.model_validate(payload or {})

    fingerprint = profile_data_dir(data_dir)
    recommendation = recommend_profile(fingerprint, requirement)

    if args.json:
        print(
            json.dumps(
                {
                    "fingerprint": fingerprint.model_dump(),
                    "requirement": requirement.model_dump(),
                    "recommendation": recommendation.model_dump(),
                },
                indent=2,
            )
        )
        return

    report = build_report_markdown(fingerprint, requirement, recommendation)
    print(report)
    if args.output:
        Path(args.output).write_text(report, encoding="utf-8")
        print(f"Wrote report to {args.output}")


if __name__ == "__main__":
    main()
