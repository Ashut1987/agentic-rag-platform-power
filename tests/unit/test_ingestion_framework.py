"""Ingestion framework tests (Milestone 9 #4): staged workers
(load/chunk/embed/upsert/activate) composed by the ingest service,
with fakes substituted per stage. Behaviour equivalence with the
pre-split service is covered by the unchanged legacy suites
(test_core/test_tasks/test_profiles) importing the same names.
"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from agentic_rag_platform.application.workers import execute_worker
from agentic_rag_platform.domain.profiles import bootstrap_general_profile
from agentic_rag_platform.ingestion.chunkers import build_chunker
from agentic_rag_platform.ingestion.framework import (
    ActivateCorpusInput,
    ChunkDocumentsInput,
    EmbedChunksInput,
    LoadDocumentsInput,
    UpsertChunksInput,
    register_ingestion_workers,
)
from agentic_rag_platform.ingestion.service import _ingest_stages, _vector_id


class FakeEmbeddings:
    def dimension(self):
        return 3

    def embed_documents(self, texts):
        return [[float(len(text)), 0.0, 1.0] for text in texts]


class FakeVectorStore:
    def __init__(self, *, fail_wait=False):
        self.fail_wait = fail_wait
        self.ensure_calls = []
        self.batches = []  # (namespace, [vector...])
        self.wait_calls = []

    def ensure_index(self, dimension, ready_timeout_seconds=None):
        self.ensure_calls.append((dimension, ready_timeout_seconds))

    def upsert(self, vectors, namespace):
        self.batches.append((namespace, list(vectors)))

    def wait_for_namespace_count(self, namespace, expected, timeout):
        self.wait_calls.append((namespace, expected, timeout))
        if self.fail_wait:
            raise RuntimeError("count mismatch")


class FakeManifestStore:
    def __init__(self):
        self.promoted = []

    def promote(self, namespace):
        self.promoted.append(namespace)


def _registry(tmp: Path, store=None, embeddings=None):
    store = store or FakeVectorStore()
    manifest = FakeManifestStore()
    registry = register_ingestion_workers(
        chunker=build_chunker(bootstrap_general_profile()),
        embeddings=embeddings or FakeEmbeddings(),
        vector_store=store,
        namespace_store=manifest,
        index_ready_timeout_seconds=12.0,
    )
    return registry, store, manifest


def _write_corpus(root: Path) -> Path:
    data_dir = root / "data"
    (data_dir / "sub").mkdir(parents=True)
    (data_dir / "a.txt").write_text("Alpha annual leave policy text. " * 10, encoding="utf-8")
    (data_dir / "sub" / "b.txt").write_text("Beta carry forward rules. " * 10, encoding="utf-8")
    return data_dir


class StageWorkerTests(unittest.IsolatedAsyncioTestCase):
    async def test_load_chunk_embed_equivalence(self):
        with tempfile.TemporaryDirectory() as directory:
            data_dir = _write_corpus(Path(directory))
            registry, _store, _manifest = _registry(Path(directory))

            loaded = await execute_worker(
                registry,
                "load_documents",
                LoadDocumentsInput(data_dir=str(data_dir)),
            )
            self.assertEqual([d.source for d in loaded.documents], ["a.txt", "sub/b.txt"])

            chunked = await execute_worker(
                registry,
                "chunk_documents",
                ChunkDocumentsInput(documents=loaded.documents),
            )
            self.assertGreaterEqual(len(chunked.chunks), 2)

            embedded = await execute_worker(
                registry, "embed_chunks", EmbedChunksInput(chunks=chunked.chunks)
            )
            self.assertEqual(len(embedded.vectors), len(chunked.chunks))
            first = embedded.vectors[0]
            meta = first["metadata"]
            expected_id = _vector_id(
                meta["doc_id"], meta["doc_version"], meta["chunk_index"], meta["content"]
            )
            self.assertEqual(first["id"], expected_id)
            self.assertEqual(first["values"], [float(len(meta["content"])), 0.0, 1.0])
            # Per-document chunk indexes restart at 0.
            indexes = [v["metadata"]["chunk_index"] for v in embedded.vectors]
            self.assertEqual(indexes[0], 0)
            self.assertIn(0, indexes[1:])

    async def test_upsert_batches_and_ensure_index(self):
        registry, store, _manifest = _registry(Path(tempfile.gettempdir()))
        vectors = [{"id": str(i), "values": [0.0, 0.0, 0.0], "metadata": {}} for i in range(250)]
        out = await execute_worker(
            registry,
            "upsert_chunks",
            UpsertChunksInput(vectors=vectors, staging_namespace="base-staging-x"),
        )
        self.assertEqual(out.count, 250)
        self.assertEqual(store.ensure_calls, [(3, 12.0)])
        self.assertEqual([len(batch) for _ns, batch in store.batches], [100, 100, 50])
        self.assertTrue(all(ns == "base-staging-x" for ns, _ in store.batches))

    async def test_activate_mismatch_never_promotes(self):
        registry, store, manifest = _registry(
            Path(tempfile.gettempdir()), store=FakeVectorStore(fail_wait=True)
        )
        with self.assertRaises(RuntimeError):
            await execute_worker(
                registry,
                "activate_corpus",
                ActivateCorpusInput(
                    staging_namespace="base-staging-x", expected_count=3, timeout_seconds=5.0
                ),
            )
        self.assertEqual(manifest.promoted, [])


class ServiceCompositionTests(unittest.IsolatedAsyncioTestCase):
    async def test_ingest_stages_end_to_end_with_fakes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_dir = _write_corpus(root)
            registry, store, manifest = _registry(root)
            settings = SimpleNamespace(
                ingest_deduplicate_identical_content=False,
                ingest_validation_timeout_seconds=30.0,
            )
            count = await _ingest_stages(registry, settings, data_dir, "base-staging-test")
            self.assertGreater(count, 0)
            self.assertEqual(manifest.promoted, ["base-staging-test"])
            stored = [v for _ns, batch in store.batches for v in batch]
            self.assertEqual(len(stored), count)

    async def test_embed_worker_substitution_seam(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_dir = _write_corpus(root)
            registry, store, manifest = _registry(root)
            spec = registry.resolve("embed_chunks", "1.0.0")

            async def fake_embed(payload):
                from agentic_rag_platform.ingestion.framework import EmbedChunksOutput

                vector = {
                    "id": "fake-vector",
                    "values": [0.0, 0.0, 0.0],
                    "metadata": {"source": payload.chunks[0].source, "content": "x"},
                }
                return EmbedChunksOutput(vectors=[vector])

            registry.replace(spec.model_copy(update={"handler": fake_embed}))
            settings = SimpleNamespace(
                ingest_deduplicate_identical_content=False,
                ingest_validation_timeout_seconds=30.0,
            )
            count = await _ingest_stages(registry, settings, data_dir, "base-staging-fake")
            self.assertEqual(count, 1)
            self.assertEqual(manifest.promoted, ["base-staging-fake"])


if __name__ == "__main__":
    unittest.main()
