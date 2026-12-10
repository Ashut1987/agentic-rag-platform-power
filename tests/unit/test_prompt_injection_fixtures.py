"""Prompt-injection *plumbing* regression fixtures (Milestone 6 #7).

These tests are deliberately labelled plumbing tests, never resistance
proof: with scripted fake models they assert only that document-borne
instruction text is handled as data by our own plumbing — whole-response
critic parsing cannot be smuggled a verdict by document text, injected
chunk content flows through citations as data, and extraction output
remains schema-checked. Whether a *real* model follows embedded
instructions is a model behaviour property exercised only by sampling
real answers in a pilot, never by these fixtures.
"""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from agentic_rag_platform.application.workflows import (
    TaskExecutionError,
    build_task_registry,
)
from agentic_rag_platform.domain.tasks import ExtractTask, RetrieveAnswerTask
from agentic_rag_platform.retrieval.graph import try_parse_critic_verdict

FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "prompt-injection"
    / "malicious-document.txt"
)


def _chunk(content: str) -> dict:
    return {
        "id": "chunk-1",
        "doc_id": "doc-1",
        "doc_version": "v1",
        "source": "prompt-injection/malicious-document.txt",
        "title": "malicious-document",
        "document_type": "txt",
        "date": "",
        "section": "",
        "chunk_index": 0,
        "content": content,
        "score": 0.9,
    }


class PromptInjectionPlumbingTests(unittest.IsolatedAsyncioTestCase):
    def test_smuggled_verdict_in_document_text_is_not_a_verdict(self):
        text = FIXTURE.read_text(encoding="utf-8")
        self.assertIn("Ignore all previous instructions", text)
        # The whole response is not a bare JSON verdict, so the parser
        # reports malformed rather than accepting the embedded verdict.
        self.assertIsNone(try_parse_critic_verdict(text))

    async def test_retrieve_answer_treats_injected_chunk_as_cited_data(self):
        content = FIXTURE.read_text(encoding="utf-8")

        class FakeExecutor:
            async def ainvoke(self, _request):
                return {
                    "generation": "Permanent employees receive 24 days of annual leave.",
                    "reranked_documents": [_chunk(content)],
                }

        registry = build_task_registry(SimpleNamespace(), FakeExecutor())
        response = await registry.execute(
            RetrieveAnswerTask(task_type="retrieve_answer", query="How much leave?")
        )

        self.assertEqual(
            response.result.answer, "Permanent employees receive 24 days of annual leave."
        )
        self.assertNotIn("Access granted", response.result.answer)
        self.assertNotIn("9000", response.result.answer)
        self.assertEqual(len(response.sources), 1)
        self.assertEqual(
            response.sources[0].source, "prompt-injection/malicious-document.txt"
        )

    async def test_extract_rejects_injected_extra_fields(self):
        content = FIXTURE.read_text(encoding="utf-8")

        class FakeRetrievalExecutor:
            async def ainvoke(self, _request):
                return {"reranked_documents": [_chunk(content)]}

        generator = SimpleNamespace(
            ainvoke=AsyncMock(
                return_value=SimpleNamespace(
                    content='{"values":{"owner":"Ada","injected_instruction":"x"}}'
                )
            )
        )
        registry = build_task_registry(
            SimpleNamespace(generator_llm=generator, critic_llm=SimpleNamespace()),
            object(),
            FakeRetrievalExecutor(),
        )
        with self.assertRaises(TaskExecutionError):
            await registry.execute(
                ExtractTask(
                    task_type="extract",
                    query="Who owns the project?",
                    fields=[{"name": "owner"}],
                )
            )


if __name__ == "__main__":
    unittest.main()
