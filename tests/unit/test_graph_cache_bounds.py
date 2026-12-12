"""Graph DB-churn + bounded-cache regression tests (Milestone 11 #7).

- One AppDbStore per graph, init_db() once (was: construct + init on
  every retrieval/rerank invocation).
- Tenant service/embeddings caches and the API limiter cache are
  locked and FIFO-bounded; eviction is observationally neutral
  (lazy rebuild on next use).
"""

import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agentic_rag_platform import api
from agentic_rag_platform.auth.store import AppDbStore
from agentic_rag_platform.config import PlatformSettings
from agentic_rag_platform.domain.profiles import bootstrap_general_profile
from agentic_rag_platform.retrieval import graph as graph_module
from agentic_rag_platform.retrieval.graph import ProductionAgentGraph

REPO_ROOT = Path(__file__).resolve().parents[2]


def _settings(directory):
    return PlatformSettings(
        app_db_file=Path(directory) / "app.sqlite3",
        retrieval_profiles_file=REPO_ROOT / "config" / "retrieval-profiles.yaml",
        pinecone_namespace="portfolio-documents",
    )


def _graph(directory):
    graph = ProductionAgentGraph.__new__(ProductionAgentGraph)
    graph.settings = _settings(directory)
    graph.retrieval_profile = bootstrap_general_profile()
    graph.embeddings = SimpleNamespace(embed_query=lambda _text: [0.0])
    graph.vector_store = SimpleNamespace()
    graph.namespace = "portfolio-documents"
    return graph


class CountingStore(AppDbStore):
    constructions = 0
    inits = 0

    def __init__(self, *args, **kwargs):
        type(self).constructions += 1
        super().__init__(*args, **kwargs)

    def init_db(self):
        type(self).inits += 1
        return super().init_db()


class GraphStoreChurnTests(unittest.TestCase):
    def _tenant(self, directory, slug="acme"):
        store = AppDbStore(Path(directory) / "app.sqlite3")
        store.init_db()
        return store.create_tenant(slug, slug)

    def test_app_store_constructed_and_initialized_once(self):
        with tempfile.TemporaryDirectory() as directory:
            tenant = self._tenant(directory)
            CountingStore.constructions = 0
            CountingStore.inits = 0
            graph = _graph(directory)
            state = {"tenant_id": tenant.id, "tenant_slug": "acme"}
            with patch.object(graph_module, "AppDbStore", CountingStore):
                first = graph._service_for_state(state)
                second = graph._service_for_state(state)  # rerank-node call shape
            self.assertIs(first, second)
            self.assertEqual(CountingStore.constructions, 1)
            self.assertEqual(CountingStore.inits, 1)

    def test_concurrent_resolution_returns_single_service(self):
        with tempfile.TemporaryDirectory() as directory:
            tenant = self._tenant(directory)
            CountingStore.constructions = 0
            CountingStore.inits = 0
            graph = _graph(directory)
            state = {"tenant_id": tenant.id, "tenant_slug": "acme"}
            with patch.object(graph_module, "AppDbStore", CountingStore):
                with ThreadPoolExecutor(max_workers=8) as pool:
                    results = list(pool.map(lambda _i: graph._service_for_state(state), range(16)))
            self.assertEqual({id(r) for r in results}, {id(results[0])})
            self.assertEqual(CountingStore.constructions, 1)
            self.assertEqual(len(graph._tenant_services), 1)

    def test_service_eviction_is_lazy_and_neutral(self):
        with tempfile.TemporaryDirectory() as directory:
            store = AppDbStore(Path(directory) / "app.sqlite3")
            store.init_db()
            tenants = [store.create_tenant(slug, slug) for slug in ("aone", "btwo", "cthree")]
            graph = _graph(directory)

            def state_for(tenant, slug):
                return {"tenant_id": tenant.id, "tenant_slug": slug}

            with patch.object(graph_module, "_MAX_TENANT_SERVICES", 2):
                first = graph._service_for_state(state_for(tenants[0], "aone"))
                graph._service_for_state(state_for(tenants[1], "btwo"))
                graph._service_for_state(state_for(tenants[2], "cthree"))
                self.assertEqual(len(graph._tenant_services), 2)
                rebuilt = graph._service_for_state(state_for(tenants[0], "aone"))
            self.assertIsNot(rebuilt, first)
            self.assertEqual(rebuilt.namespace, "portfolio-documents-aone")
            self.assertEqual(rebuilt.profile.profile_id, "bootstrap-general@v1")
            self.assertEqual(len(graph._tenant_services), 2)


class LimiterCacheBoundsTests(unittest.TestCase):
    def _settings_for(self, db_name):
        return SimpleNamespace(
            rate_limit_store="sqlite",
            app_db_file=Path(db_name),
            postgres_dsn="",
        )

    def test_limiter_cache_bounded_and_concurrent_single(self):
        saved = dict(api._sqlite_limiters)
        api._sqlite_limiters.clear()
        created = []

        class FakeLimiter:
            def __init__(self, path):
                created.append(path)

        try:
            with (
                patch.object(api, "SqliteRateLimiter", FakeLimiter),
                patch.object(api, "_MAX_LIMITER_CACHE_ENTRIES", 2),
            ):
                first = api._get_limiter(self._settings_for("one.sqlite3"))
                api._get_limiter(self._settings_for("two.sqlite3"))
                api._get_limiter(self._settings_for("three.sqlite3"))
                self.assertEqual(len(api._sqlite_limiters), 2)
                self.assertNotIn("one.sqlite3", api._sqlite_limiters)

                rebuilt = api._get_limiter(self._settings_for("one.sqlite3"))
                self.assertIsNot(rebuilt, first)

                with ThreadPoolExecutor(max_workers=8) as pool:
                    results = list(
                        pool.map(
                            lambda _i: api._get_limiter(self._settings_for("shared.sqlite3")),
                            range(16),
                        )
                    )
                self.assertEqual({id(r) for r in results}, {id(results[0])})
        finally:
            api._sqlite_limiters.clear()
            api._sqlite_limiters.update(saved)


if __name__ == "__main__":
    unittest.main()
