"""Live Postgres+pgvector integration test for PgVectorStore.

Skipped unless TEST_PGVECTOR_DSN points at a throwaway database, e.g.:

    docker run --rm -e POSTGRES_PASSWORD=testpass -p 55432:5432 pgvector/pgvector:pg17
    $env:TEST_PGVECTOR_DSN = "postgresql://postgres:<password>@127.0.0.1:55432/postgres"
    python -m pytest tests/integration/test_pgvector_live.py -q
"""

import os
import unittest
import uuid

from agentic_rag_platform.providers.pgvector_store import PgVectorStore

DSN = os.getenv("TEST_PGVECTOR_DSN")


@unittest.skipUnless(DSN, "TEST_PGVECTOR_DSN not set; live pgvector test skipped")
class PgVectorLiveTests(unittest.TestCase):
    def test_dense_keyword_and_lifecycle_roundtrip(self):
        store = PgVectorStore(DSN, table="document_chunks_test")
        namespace = f"test-{uuid.uuid4().hex}"
        try:
            store.ensure_index(3)
            store.upsert(
                [
                    {
                        "id": "chunk-1",
                        "values": [1.0, 0.0, 0.0],
                        "metadata": {
                            "content": "metering calibration annual procedure",
                            "source": "manual.txt",
                            "title": "manual",
                            "document_type": "txt",
                            "doc_id": "d1",
                            "doc_version": "v1",
                            "chunk_index": 0,
                            "retrieval_profile": "bootstrap-general@v1",
                        },
                    },
                    {
                        "id": "chunk-2",
                        "values": [0.0, 1.0, 0.0],
                        "metadata": {
                            "content": "payroll reimbursement approval process",
                            "source": "handbook.txt",
                            "title": "handbook",
                            "document_type": "txt",
                            "doc_id": "d2",
                            "doc_version": "v1",
                            "chunk_index": 0,
                            "retrieval_profile": "bootstrap-general@v1",
                        },
                    },
                ],
                namespace,
            )
            store.wait_for_namespace_count(namespace, 2, timeout_seconds=10)

            dense = store.query([1.0, 0.0, 0.0], top_k=2, namespace=namespace)
            self.assertEqual(dense[0]["id"], "chunk-1")
            self.assertGreater(dense[0]["score"], 0.99)

            keyword = store.keyword_query("metering calibration", top_k=2, namespace=namespace)
            self.assertEqual([match["id"] for match in keyword], ["chunk-1"])

            filtered = store.query(
                [1.0, 0.0, 0.0],
                top_k=2,
                namespace=namespace,
                filter={"source": {"$eq": "handbook.txt"}},
            )
            self.assertEqual([match["id"] for match in filtered], ["chunk-2"])

            self.assertTrue(store.ping())
        finally:
            import psycopg

            with psycopg.connect(DSN) as conn:
                with conn.cursor() as cur:
                    cur.execute("DROP TABLE IF EXISTS document_chunks_test")
                conn.commit()


if __name__ == "__main__":
    unittest.main()
