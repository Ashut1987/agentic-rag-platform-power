import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from langchain_core.documents import Document

from agentic_rag_platform.profiling.fingerprint import profile_documents
from agentic_rag_platform.profiling.models import ClientRequirement, CorpusFingerprint
from agentic_rag_platform.profiling.selector import (
    build_report_markdown,
    main,
    recommend_profile,
)


def _doc(content, doc_id="d1", version="v1"):
    return Document(
        page_content=content,
        metadata={"source": f"{doc_id}.txt", "doc_id": doc_id, "doc_version": version},
    )


def _fingerprint(**overrides):
    values = {
        "document_count": 10,
        "total_chars": 40000,
        "approx_total_tokens": 10000,
        "avg_doc_tokens": 1000.0,
        "p95_doc_tokens": 1800.0,
        "heading_ratio": 0.02,
        "clause_density_per_1k_tokens": 0.5,
        "table_line_ratio": 0.0,
        "code_line_ratio": 0.0,
        "duplicate_rate": 0.0,
        "avg_paragraph_tokens": 120.0,
        "script_shares": {"latin": 0.98},
        "dominant_language_hint": "en",
    }
    values.update(overrides)
    return CorpusFingerprint(**values)


class FingerprintTests(unittest.TestCase):
    def test_legal_corpus_signals(self):
        content = (
            "1. General provisions\n"
            "The operator shall maintain metering records for every connection point.\n"
            "1.1 Definitions\n"
            "Meter means a device approved under these regulations for billing.\n"
            "1.2 Scope\n"
            "These regulations apply to all distribution licensees in the state.\n"
            "2. Metering standards\n"
            "Meters shall be calibrated annually by an accredited laboratory.\n"
            "2.1 Accuracy classes\n"
            "Class 1 meters shall be used for billing consumers above ten kilowatts.\n"
        )

        fingerprint = profile_documents([_doc(content)])

        self.assertGreater(fingerprint.clause_density_per_1k_tokens, 2.0)
        self.assertGreater(fingerprint.heading_ratio, 0.2)
        self.assertEqual(fingerprint.dominant_language_hint, "en")

    def test_devanagari_text_detects_hindi(self):
        content = "यह एक परीक्षण दस्तावेज़ है। मीटरिंग नियम सभी उपभोक्ताओं पर लागू होते हैं। " * 10

        fingerprint = profile_documents([_doc(content)])

        self.assertEqual(fingerprint.dominant_language_hint, "hi")
        self.assertGreater(fingerprint.script_shares.get("devanagari", 0.0), 0.5)

    def test_duplicate_rate(self):
        docs = [_doc("same text", "d1", "hash-a"), _doc("same text", "d2", "hash-a")]

        fingerprint = profile_documents(docs)

        self.assertEqual(fingerprint.duplicate_rate, 0.5)


class SelectorTests(unittest.TestCase):
    def test_no_input_legal_corpus_recommends_structure_aware(self):
        fingerprint = _fingerprint(
            heading_ratio=0.25, clause_density_per_1k_tokens=6.0, avg_doc_tokens=1500.0
        )

        recommendation = recommend_profile(fingerprint, ClientRequirement())

        self.assertEqual(recommendation.archetype, "legal-regulatory")
        self.assertEqual(recommendation.overrides["chunking"]["strategy"], "structure-aware")
        self.assertEqual(recommendation.overrides["chunking"]["chunk_size"], 512)
        self.assertTrue(any("structure-aware" in item for item in recommendation.rationale))

    def test_explicit_client_inputs_override_defaults(self):
        fingerprint = _fingerprint(
            dominant_language_hint="hi", script_shares={"latin": 0.3, "devanagari": 0.7}
        )
        requirement = ClientRequirement(
            query_languages=["hi"],
            exact_term_importance="high",
            quality_priority="quality",
            hardware_class="gpu",
        )

        recommendation = recommend_profile(fingerprint, requirement)

        self.assertEqual(recommendation.overrides["embedding"]["model"], "BAAI/bge-m3")
        self.assertEqual(recommendation.overrides["retrieval"]["mode"], "hybrid")
        self.assertEqual(recommendation.overrides["retrieval"]["candidate_k"], 40)
        self.assertEqual(recommendation.overrides["reranking"]["strategy"], "cross-encoder")
        self.assertTrue(any("pgvector" in warning for warning in recommendation.warnings))
        self.assertTrue(
            any("sentence-transformers" in warning for warning in recommendation.warnings)
        )

    def test_simple_corpus_needs_no_dial_overrides(self):
        fingerprint = _fingerprint(document_count=4, avg_doc_tokens=300.0, approx_total_tokens=1200)

        recommendation = recommend_profile(fingerprint, ClientRequirement())

        self.assertEqual(recommendation.archetype, "support-kb")
        self.assertNotIn("chunking", recommendation.overrides)
        self.assertNotIn("embedding", recommendation.overrides)
        self.assertGreater(recommendation.estimated_chunks, 0)

    def test_report_markdown_contains_delta(self):
        fingerprint = _fingerprint(heading_ratio=0.25, clause_density_per_1k_tokens=6.0)
        requirement = ClientRequirement()
        recommendation = recommend_profile(fingerprint, requirement)

        report = build_report_markdown(fingerprint, requirement, recommendation)

        self.assertIn("extends: bootstrap-general", report)
        self.assertIn("legal-regulatory", report)


class CliTests(unittest.TestCase):
    def test_main_json_smoke_on_temp_corpus(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "leave.txt").write_text(
                "Annual leave entitlement is 24 days. "
                "A maximum of 5 days may be carried forward.\n" * 10,
                encoding="utf-8",
            )
            argv = ["agentic-rag-profile-corpus", "--data-dir", directory, "--json"]
            buffer = io.StringIO()
            with patch.object(sys, "argv", argv), redirect_stdout(buffer):
                main()

        payload = json.loads(buffer.getvalue())
        self.assertEqual(payload["recommendation"]["base_profile"], "bootstrap-general")
        self.assertGreaterEqual(payload["fingerprint"]["document_count"], 1)


if __name__ == "__main__":
    unittest.main()
