import json
import unittest
from types import SimpleNamespace

from agentic_rag_platform.config import ConfigurationError
from agentic_rag_platform.providers.pgvector_store import PgVectorStore
from agentic_rag_platform.providers.vector_store import build_vector_store


class FakeCursor:
    def __init__(self, connection):
        self.connection = connection
        self._rows = []
        self._one = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=()):
        text = sql.as_string(None) if hasattr(sql, "as_string") else str(sql)
        self.connection.statements.append((text, params))
        sql = text
        if "DISTINCT namespace" in sql:
            self._rows = [(name,) for name in self.connection.namespaces]
        elif sql.strip().startswith("DELETE"):
            self.rowcount = self.connection.delete_count
        elif "atttypmod" in sql:
            self._one = (self.connection.dimension,) if self.connection.dimension else None
        elif "count(*)" in sql:
            self._one = (self.connection.count,)
        elif "ts_rank" in sql:
            self._rows = self.connection.keyword_rows
        elif "<=>" in sql:
            self._rows = self.connection.query_rows

    def executemany(self, sql, rows):
        text = sql.as_string(None) if hasattr(sql, "as_string") else str(sql)
        self.connection.executemany_calls.append((text, list(rows)))

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._one


class FakeConnection:
    def __init__(
        self,
        *,
        dimension=384,
        query_rows=None,
        keyword_rows=None,
        count=0,
        namespaces=None,
        delete_count=0,
    ):
        self.dimension = dimension
        self.query_rows = query_rows or []
        self.keyword_rows = keyword_rows or []
        self.count = count
        self.namespaces = namespaces or []
        self.delete_count = delete_count
        self.statements = []
        self.executemany_calls = []
        self.commits = 0
        self.closed = False

    def cursor(self):
        return FakeCursor(self)

    def commit(self):
        self.commits += 1

    def close(self):
        self.closed = True


def _store(connection, **kwargs):
    return PgVectorStore(connection_factory=lambda: connection, **kwargs)


class PgVectorStoreTests(unittest.TestCase):
    def test_ensure_index_creates_extension_table_and_indexes(self):
        conn = FakeConnection(dimension=384)
        store = _store(conn)

        store.ensure_index(384)

        sql = "\n".join(statement for statement, _params in conn.statements)
        self.assertIn("CREATE EXTENSION IF NOT EXISTS vector", sql)
        self.assertIn("embedding vector(384)", sql)
        self.assertIn("USING hnsw (embedding vector_cosine_ops)", sql)
        self.assertIn("USING gin (search_text)", sql)

    def test_ensure_dimension_mismatch_fails(self):
        store = _store(FakeConnection(dimension=768))

        with self.assertRaises(ConfigurationError):
            store.ensure_dimension(384)

    def test_query_returns_normalized_matches_with_eq_filter(self):
        metadata = {"content": "metering evidence", "source": "doc.txt"}
        conn = FakeConnection(query_rows=[("chunk-1", metadata, 0.91)])
        store = _store(conn)

        matches = store.query(
            [0.1, 0.2],
            top_k=5,
            namespace="ns1",
            filter={"document_type": {"$eq": "txt"}},
        )

        self.assertEqual(matches, [{"id": "chunk-1", "score": 0.91, "metadata": metadata}])
        self.assertIn("set_config('app.tenant_namespace'", conn.statements[0][0])
        sql, params = next(s for s in conn.statements if "<=>" in s[0])
        self.assertIn("embedding <=> %s::vector", sql)
        self.assertIn("metadata @> %s::jsonb", sql)
        self.assertIn("ns1", params)
        self.assertIn(json.dumps({"document_type": "txt"}), params)

    def test_keyword_query_uses_full_text_search(self):
        metadata = {"content": "metering evidence"}
        conn = FakeConnection(keyword_rows=[("chunk-9", metadata, 0.42)])
        store = _store(conn)

        matches = store.keyword_query("metering", top_k=3, namespace="ns1")

        self.assertEqual(matches[0]["id"], "chunk-9")
        sql, params = next(s for s in conn.statements if "plainto_tsquery" in s[0])
        self.assertIn("plainto_tsquery('simple', %s)", sql)
        self.assertEqual(params[0], "metering")
        self.assertEqual(params[-1], 3)

    def test_upsert_inserts_with_namespace_and_metadata_json(self):
        conn = FakeConnection()
        store = _store(conn)

        store.upsert(
            [{"id": "chunk-1", "values": [0.1, 0.2], "metadata": {"source": "doc.txt"}}],
            "ns1",
        )

        sql, rows = conn.executemany_calls[0]
        self.assertIn("ON CONFLICT (namespace, chunk_id)", sql)
        namespace, chunk_id, vector, metadata_json = rows[0]
        self.assertEqual((namespace, chunk_id), ("ns1", "chunk-1"))
        self.assertEqual(vector, [0.1, 0.2])
        self.assertEqual(json.loads(metadata_json), {"source": "doc.txt"})

    def test_unsupported_filter_operator_fails(self):
        store = _store(FakeConnection())

        with self.assertRaises(ConfigurationError):
            store.query([0.0], top_k=1, namespace="ns1", filter={"year": {"$gt": 2020}})

    def test_list_and_delete_namespace(self):
        conn = FakeConnection(namespaces=["ns-a", "ns-b"], delete_count=4)
        store = _store(conn)

        self.assertEqual(store.list_namespaces(), ["ns-a", "ns-b"])
        store.delete_namespace("ns-a")

        sql, params = conn.statements[-1]
        self.assertIn("DELETE FROM", sql)
        self.assertEqual(params, ("ns-a",))

    def test_namespace_count_and_ping(self):
        store = _store(FakeConnection(count=7))

        self.assertEqual(store.namespace_vector_count("ns1"), 7)
        store.wait_for_namespace_count("ns1", 7, timeout_seconds=1)
        self.assertTrue(store.ping())

    def test_invalid_table_name_rejected(self):
        with self.assertRaises(ConfigurationError):
            PgVectorStore("dsn", table="x; DROP TABLE y")

    def test_build_vector_store_pgvector_requires_dsn(self):
        with self.assertRaises(ConfigurationError):
            build_vector_store(SimpleNamespace(vector_store_backend="pgvector", postgres_dsn=None))

        store = build_vector_store(
            SimpleNamespace(vector_store_backend="pgvector", postgres_dsn="host=localhost")
        )
        self.assertIsInstance(store, PgVectorStore)


if __name__ == "__main__":
    unittest.main()
