import unittest
from types import SimpleNamespace

from agentic_rag_platform.config import ConfigurationError
from agentic_rag_platform.providers.vector_store import PineconeVectorStore
from agentic_rag_platform.storage.prune import prune_namespaces


class FakeAdminStore:
    def __init__(self, namespaces):
        self.namespaces = list(namespaces)
        self.deleted = []

    def list_namespaces(self):
        return list(self.namespaces)

    def delete_namespace(self, namespace):
        self.deleted.append(namespace)
        self.namespaces.remove(namespace)


def _active(name):
    return SimpleNamespace(read=lambda _base: name)


class PruneTests(unittest.TestCase):
    def test_dry_run_reports_candidates_without_deleting(self):
        store = FakeAdminStore(
            ["base-staging-old", "base-staging-active", "base", "other-staging-x"]
        )

        result = prune_namespaces(store, _active("base-staging-active"), "base")

        self.assertEqual(result["candidates"], ["base-staging-old"])
        self.assertEqual(result["deleted"], [])
        self.assertEqual(store.deleted, [])

    def test_execute_deletes_superseded_staging_only(self):
        store = FakeAdminStore(
            ["base-staging-old", "base-staging-newer", "base-staging-active", "base"]
        )

        result = prune_namespaces(store, _active("base-staging-active"), "base", execute=True)

        self.assertEqual(result["deleted"], ["base-staging-newer", "base-staging-old"])
        self.assertEqual(store.namespaces, ["base-staging-active", "base"])

    def test_unsupported_store_fails_explicitly(self):
        with self.assertRaises(ConfigurationError):
            prune_namespaces(SimpleNamespace(), _active("base-staging-active"), "base")


class PineconeAdminTests(unittest.TestCase):
    def test_list_and_delete_namespace_delegate_to_sdk(self):
        calls = {}

        class FakeIndex:
            def list_namespaces(self):
                return ["ns-a", "ns-b"]

            def delete_namespace(self, namespace):
                calls["deleted"] = namespace

        class FakeClient:
            def Index(self, _name):
                return FakeIndex()

        store = PineconeVectorStore(index_name="idx", client=FakeClient())

        self.assertEqual(store.list_namespaces(), ["ns-a", "ns-b"])
        store.delete_namespace("ns-a")
        self.assertEqual(calls["deleted"], "ns-a")


if __name__ == "__main__":
    unittest.main()
