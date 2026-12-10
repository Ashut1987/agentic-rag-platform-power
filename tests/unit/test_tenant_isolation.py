import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException

from agentic_rag_platform.application.workflows import TaskWorkflowRegistry, principal_var
from agentic_rag_platform.auth.service import Principal
from agentic_rag_platform.auth.store import AppDbStore
from agentic_rag_platform.config import PlatformSettings
from agentic_rag_platform.domain.profiles import bootstrap_general_profile
from agentic_rag_platform.ingestion.service import _resolve_ingest_context
from agentic_rag_platform.retrieval.graph import ProductionAgentGraph
from agentic_rag_platform.storage.active_namespace import (
    TenantActiveNamespaceStore,
    tenant_namespace,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SECRET = "test-secret-at-least-32-characters-long"  # pragma: allowlist secret


def _settings(directory):
    return PlatformSettings(
        app_db_file=Path(directory) / "app.sqlite3",
        retrieval_profiles_file=REPO_ROOT / "config" / "retrieval-profiles.yaml",
        pinecone_namespace="portfolio-documents",
    )


class TenantStoreTests(unittest.TestCase):
    def test_profile_and_active_corpus_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            store = AppDbStore(Path(directory) / "app.sqlite3")
            store.init_db()
            tenant = store.create_tenant("acme", "Acme Corp")

            store.set_tenant_profile(tenant.id, "bootstrap-general")
            self.assertEqual(store.get_tenant_profile_name(tenant.id), "bootstrap-general")

            manifest = TenantActiveNamespaceStore(store, tenant.id, "bootstrap-general@v1")
            self.assertEqual(manifest.read("portfolio-documents-acme"), "portfolio-documents-acme")
            manifest.promote("portfolio-documents-acme-staging-1")
            self.assertEqual(manifest.read("fallback"), "portfolio-documents-acme-staging-1")
            record = store.get_active_corpus(tenant.id)
            self.assertEqual(record.profile_id, "bootstrap-general@v1")

    def test_tenant_namespace_derivation_and_validation(self):
        self.assertEqual(
            tenant_namespace("portfolio-documents", "acme"), "portfolio-documents-acme"
        )
        with self.assertRaises(ValueError):
            tenant_namespace("portfolio-documents", "Bad Slug!")


class IngestContextTests(unittest.TestCase):
    def test_resolve_tenant_context(self):
        with tempfile.TemporaryDirectory() as directory:
            store = AppDbStore(Path(directory) / "app.sqlite3")
            store.init_db()
            tenant = store.create_tenant("acme", "Acme Corp")
            store.set_tenant_profile(tenant.id, "bootstrap-general")

            namespace, profile, manifest = _resolve_ingest_context(_settings(directory), "acme")

            self.assertEqual(namespace, "portfolio-documents-acme")
            self.assertEqual(profile.profile_id, "bootstrap-general@v1")
            self.assertEqual(manifest.read(namespace), namespace)

    def test_unknown_tenant_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(Exception):
                _resolve_ingest_context(_settings(directory), "nope")


class GraphTenantRoutingTests(unittest.IsolatedAsyncioTestCase):
    async def test_retrieval_uses_tenant_namespace_from_db_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            store = AppDbStore(Path(directory) / "app.sqlite3")
            store.init_db()
            tenant = store.create_tenant("acme", "Acme Corp")
            store.set_active_corpus(tenant.id, "ns-acme-v1", "bootstrap-general@v1")

            captured = {}

            class FakeVectorStore:
                def query(self, _vector, *, top_k, namespace, filter=None):
                    captured["namespace"] = namespace
                    return [
                        {
                            "id": "chunk-1",
                            "score": 0.9,
                            "metadata": {
                                "content": "tenant evidence",
                                "source": "doc.txt",
                                "title": "doc",
                                "doc_id": "d1",
                                "doc_version": "v1",
                                "chunk_index": 0,
                                "retrieval_profile": "bootstrap-general@v1",
                            },
                        }
                    ]

            graph = ProductionAgentGraph.__new__(ProductionAgentGraph)
            graph.settings = _settings(directory)
            graph.retrieval_profile = bootstrap_general_profile()
            graph.embeddings = SimpleNamespace(embed_query=lambda _text: [0.0])
            graph.vector_store = FakeVectorStore()
            graph.namespace = "portfolio-documents"

            result = await graph.retrieval_node(
                {
                    "query": "evidence?",
                    "sub_queries": ["evidence?"],
                    "loop_count": 0,
                    "tenant_id": tenant.id,
                    "tenant_slug": "acme",
                }
            )

            self.assertEqual(captured["namespace"], "ns-acme-v1")
            self.assertEqual(result["retrieved_documents"][0]["id"], "chunk-1")


class PrincipalPropagationTests(unittest.IsolatedAsyncioTestCase):
    async def test_workflow_execute_sets_principal_var(self):
        captured = {}

        async def handler(_request):
            captured["principal"] = principal_var.get()
            from agentic_rag_platform.domain.tasks import (
                RetrieveAnswerResult,
                TaskResponse,
            )

            return TaskResponse(
                task_id="t1",
                task_type="retrieve_answer",
                status="completed",
                output_format="json",
                sources=[],
                warnings=[],
                artifact_refs=[],
                result=RetrieveAnswerResult(task_type="retrieve_answer", answer="ok"),
            )

        from agentic_rag_platform.application.workflows import (
            WorkflowMode,
            WorkflowStep,
        )
        from agentic_rag_platform.domain.tasks import RetrieveAnswerTask

        registry = TaskWorkflowRegistry()
        registry.register(
            "retrieve_answer",
            WorkflowMode.HYBRID,
            handler,
            (
                WorkflowStep("validate_request", WorkflowMode.FUNCTION_ONLY),
                WorkflowStep("generate_answer", WorkflowMode.LLM_ONLY),
            ),
        )
        principal = Principal(
            user_id="u1",
            email="owner@acme.test",
            tenant_id="tenant-1",
            tenant_slug="acme",
            roles=["owner"],
            scopes={"*"},
            auth_type="jwt",
        )

        await registry.execute(
            RetrieveAnswerTask(task_type="retrieve_answer", query="q?"), principal=principal
        )

        self.assertIs(captured["principal"], principal)
        self.assertIsNone(principal_var.get())


class ApiTenantRequirementTests(unittest.TestCase):
    def test_require_tenant_when_auth_enabled(self):
        from agentic_rag_platform import api

        env = {"AUTH_MODE": "local", "AUTH_JWT_SECRET": SECRET}
        principal = Principal(
            user_id="u1",
            email=None,
            tenant_id=None,
            tenant_slug=None,
            roles=[],
            scopes={"*"},
            auth_type="jwt",
        )
        with patch.dict("os.environ", env, clear=False):
            with self.assertRaises(HTTPException) as caught:
                api._require_tenant(principal)
        self.assertEqual(caught.exception.status_code, 403)

    def test_require_tenant_skipped_when_disabled(self):
        from agentic_rag_platform import api

        principal = Principal.anonymous()
        with patch.dict("os.environ", {"AUTH_MODE": "disabled"}, clear=False):
            api._require_tenant(principal)  # must not raise


if __name__ == "__main__":
    unittest.main()
