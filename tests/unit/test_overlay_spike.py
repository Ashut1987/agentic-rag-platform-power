"""Reference overlay spike end-to-end test (Milestone 10 #3).

Runs the fixture overlay (examples/overlay-spike) through the kernel
contracts with fakes at the embedder/store seams: sources load ->
schedule registration -> dispatcher routing by stake -> spike
pipeline (parser+rules) -> kernel ingestion stages -> kernel
evaluation. No kernel code was changed for app behaviour.
"""

import hashlib
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples" / "overlay-spike"))

_DIM = 64


def _vectorize(text):
    vector = [0.0] * _DIM
    for word in text.lower().split():
        digest = int(hashlib.md5(word.encode()).hexdigest(), 16)
        vector[digest % _DIM] += 1.0
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


class FakeEmbeddings:
    def dimension(self):
        return _DIM

    def embed_documents(self, texts):
        return [_vectorize(text) for text in texts]

    def embed_query(self, text):
        return _vectorize(text)


class FakeVectorStore:
    def __init__(self):
        self.namespaces = {}

    def ensure_index(self, dimension, ready_timeout_seconds=None):
        self.dimension = dimension

    def upsert(self, vectors, namespace):
        self.namespaces.setdefault(namespace, []).extend(vectors)

    def wait_for_namespace_count(self, namespace, expected, timeout):
        actual = len(self.namespaces.get(namespace, []))
        if actual != expected:
            raise RuntimeError(f"expected {expected} vectors in {namespace}, found {actual}")

    def query(self, vector, *, top_k, namespace, filter=None):
        rows = self.namespaces.get(namespace, [])
        scored = sorted(
            ((sum(a * b for a, b in zip(vector, row["values"])), row) for row in rows),
            key=lambda pair: pair[0],
            reverse=True,
        )
        return [
            {"id": row["id"], "score": score, "metadata": row["metadata"]}
            for score, row in scored[:top_k]
        ]


class FakeManifestStore:
    def __init__(self):
        self.active = None
        self.promoted = []

    def read(self, _namespace):
        return self.active

    def promote(self, namespace):
        self.promoted.append(namespace)
        self.active = namespace


class OverlaySpikeTests(unittest.IsolatedAsyncioTestCase):
    async def test_spike_runs_end_to_end_on_kernel_contracts(self):
        from overlay_spike.run import run_spike

        with tempfile.TemporaryDirectory() as directory:
            result = await run_spike(
                db_path=Path(directory) / "app.sqlite3",
                embeddings=FakeEmbeddings(),
                vector_store=FakeVectorStore(),
                manifest_store=FakeManifestStore(),
            )

        self.assertEqual(result["decision"]["pipeline_name"], "overlay_spike")
        self.assertEqual(result["decision"]["source"], "stake")
        self.assertEqual(
            result["rules"],
            [{"source": "handbook.txt", "leave_days": 24, "carry_forward_days": 5}],
        )
        self.assertGreater(result["ingested"], 0)
        self.assertTrue(result["activated_namespace"].startswith("spike-staging-"))
        self.assertEqual(result["evaluation"]["recall_at_k"], 1.0)
        self.assertEqual(result["evaluation"]["hit_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
