"""PostgreSQL + pgvector adapter for the VectorStore port (Milestone 3 PR-C).

One table holds both dense vectors (HNSW cosine) and a generated
``tsvector`` over the chunk content, so this adapter implements the
optional keyword leg (``KeywordSearchStore``) used by hybrid profiles.
``psycopg``/``pgvector`` are imported lazily so Pinecone-only deployments
never pay for them. The connection factory is injectable for tests.
"""

import json
import logging
import re
import time
from collections.abc import Mapping
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Sequence

from psycopg import sql

from ..config import ConfigurationError

logger = logging.getLogger(__name__)

_TABLE_PATTERN = re.compile(r"^[a-z_][a-z0-9_]*$")


class PgVectorStore:
    """VectorStore + KeywordSearchStore backed by Postgres/pgvector."""

    def __init__(
        self,
        dsn: Optional[str] = None,
        *,
        table: str = "document_chunks",
        connection_factory: Any = None,
    ) -> None:
        if not _TABLE_PATTERN.match(table):
            raise ConfigurationError(f"Invalid pgvector table name: {table!r}")
        self._dsn = dsn
        self._table = table
        self._connection_factory = connection_factory

    @contextmanager
    def _session(self, *, create_extension: bool = False) -> Iterator[Any]:
        if self._connection_factory is not None:
            conn = self._connection_factory()
        else:
            if not self._dsn:
                raise ConfigurationError("POSTGRES_DSN must be configured for pgvector.")
            import psycopg
            from pgvector.psycopg import register_vector

            conn = psycopg.connect(self._dsn)
            if create_extension:
                # The vector type must exist before adapters can be
                # registered (fresh databases have no extension yet).
                # Only the provisioning path (ensure_index, run as the
                # owner role) creates it; runtime sessions use a
                # least-privilege role with no DDL/superuser rights.
                with conn.cursor() as cur:
                    cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            register_vector(conn)
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # -- index lifecycle ----------------------------------------------------

    def index_dimension(self) -> Optional[int]:
        with self._session() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT a.atttypmod FROM pg_attribute a "
                "JOIN pg_class c ON c.oid = a.attrelid "
                "WHERE c.relname = %s AND a.attname = 'embedding'",
                (self._table,),
            )
            row = cur.fetchone()
        return int(row[0]) if row else None

    def ensure_dimension(self, expected_dimension: int) -> None:
        existing = self.index_dimension()
        if existing is not None and existing != expected_dimension:
            raise ConfigurationError(
                f"Table {self._table!r} uses dimension {existing}, but the configured "
                f"embedding model produces {expected_dimension} dimensions."
            )

    def ensure_index(self, dimension: int, ready_timeout_seconds: float = 60.0) -> None:
        del ready_timeout_seconds  # Postgres DDL is synchronous; kept for port parity.
        table = sql.Identifier(self._table)
        with self._session(create_extension=True) as conn, conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute(
                sql.SQL(
                    "CREATE TABLE IF NOT EXISTS {} ("
                    "namespace TEXT NOT NULL, "
                    "chunk_id TEXT NOT NULL, "
                    "embedding vector({}) NOT NULL, "
                    "metadata JSONB NOT NULL, "
                    "search_text TSVECTOR GENERATED ALWAYS AS "
                    "(to_tsvector('simple', metadata->>'content')) STORED, "
                    "PRIMARY KEY (namespace, chunk_id))"
                ).format(table, sql.Literal(int(dimension)))
            )
            cur.execute(
                sql.SQL(
                    "CREATE INDEX IF NOT EXISTS {} ON {} USING hnsw (embedding vector_cosine_ops)"
                ).format(sql.Identifier(f"{self._table}_embedding_hnsw"), table)
            )
            cur.execute(
                sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} USING gin (search_text)").format(
                    sql.Identifier(f"{self._table}_search_gin"), table
                )
            )
            cur.execute(
                sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (namespace)").format(
                    sql.Identifier(f"{self._table}_namespace_idx"), table
                )
            )
        self.ensure_dimension(dimension)

    # -- helpers --------------------------------------------------------------

    @staticmethod
    def _metadata_conditions(
        filter: Optional[Mapping[str, Any]],
    ) -> tuple[Any, List[Any]]:
        clauses: List[Any] = []
        params: List[Any] = []
        for key, condition in (filter or {}).items():
            if not isinstance(condition, Mapping) or set(condition) != {"$eq"}:
                raise ConfigurationError(
                    f"pgvector adapter supports only $eq metadata filters, got {condition!r}."
                )
            clauses.append(sql.SQL(" AND metadata @> %s::jsonb"))
            params.append(json.dumps({key: condition["$eq"]}))
        fragment = sql.SQL("").join(clauses) if clauses else sql.SQL("")
        return fragment, params

    @staticmethod
    def _apply_tenant_context(cur: Any, namespace: str) -> None:
        """Set the RLS tenant namespace for this transaction (deploy/postgres-rls.sql)."""
        cur.execute("SELECT set_config('app.tenant_namespace', %s, true)", (namespace,))

    # -- data operations ------------------------------------------------------

    def upsert(self, vectors: Sequence[Mapping[str, Any]], namespace: str) -> None:
        rows = [
            (
                namespace,
                str(vector["id"]),
                list(vector["values"]),
                json.dumps(dict(vector.get("metadata") or {})),
            )
            for vector in vectors
        ]
        with self._session() as conn, conn.cursor() as cur:
            self._apply_tenant_context(cur, namespace)
            cur.executemany(
                sql.SQL(
                    "INSERT INTO {} (namespace, chunk_id, embedding, metadata) "
                    "VALUES (%s, %s, %s, %s::jsonb) "
                    "ON CONFLICT (namespace, chunk_id) DO UPDATE SET "
                    "embedding = EXCLUDED.embedding, metadata = EXCLUDED.metadata"
                ).format(sql.Identifier(self._table)),
                rows,
            )

    def query(
        self,
        vector: Sequence[float],
        *,
        top_k: int,
        namespace: str,
        filter: Optional[Mapping[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        conditions, params = self._metadata_conditions(filter)
        with self._session() as conn, conn.cursor() as cur:
            self._apply_tenant_context(cur, namespace)
            cur.execute(
                sql.SQL(
                    "SELECT chunk_id, metadata, 1 - (embedding <=> %s::vector) AS score "
                    "FROM {} WHERE namespace = %s{} "
                    "ORDER BY embedding <=> %s::vector LIMIT %s"
                ).format(sql.Identifier(self._table), conditions),
                [list(vector), namespace, *params, list(vector), int(top_k)],
            )
            rows = cur.fetchall()
        return [
            {"id": str(chunk_id), "score": float(score), "metadata": dict(metadata)}
            for chunk_id, metadata, score in rows
        ]

    def keyword_query(
        self,
        text: str,
        *,
        top_k: int,
        namespace: str,
        filter: Optional[Mapping[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        conditions, params = self._metadata_conditions(filter)
        with self._session() as conn, conn.cursor() as cur:
            self._apply_tenant_context(cur, namespace)
            cur.execute(
                sql.SQL(
                    "SELECT chunk_id, metadata, "
                    "ts_rank(search_text, plainto_tsquery('simple', %s)) AS score "
                    "FROM {} "
                    "WHERE namespace = %s AND search_text @@ plainto_tsquery('simple', %s){} "
                    "ORDER BY score DESC LIMIT %s"
                ).format(sql.Identifier(self._table), conditions),
                [text, namespace, text, *params, int(top_k)],
            )
            rows = cur.fetchall()
        return [
            {"id": str(chunk_id), "score": float(score), "metadata": dict(metadata)}
            for chunk_id, metadata, score in rows
        ]

    def list_namespaces(self) -> List[str]:
        with self._session() as conn, conn.cursor() as cur:
            cur.execute(
                sql.SQL("SELECT DISTINCT namespace FROM {} ORDER BY namespace").format(
                    sql.Identifier(self._table)
                )
            )
            rows = cur.fetchall()
        return [str(row[0]) for row in rows]

    def delete_namespace(self, namespace: str) -> None:
        with self._session() as conn, conn.cursor() as cur:
            self._apply_tenant_context(cur, namespace)
            cur.execute(
                sql.SQL("DELETE FROM {} WHERE namespace = %s").format(sql.Identifier(self._table)),
                (namespace,),
            )

    def namespace_vector_count(self, namespace: str) -> Optional[int]:
        with self._session() as conn, conn.cursor() as cur:
            self._apply_tenant_context(cur, namespace)
            cur.execute(
                sql.SQL("SELECT count(*) FROM {} WHERE namespace = %s").format(
                    sql.Identifier(self._table)
                ),
                (namespace,),
            )
            row = cur.fetchone()
        return int(row[0]) if row else 0

    def wait_for_namespace_count(
        self, namespace: str, expected_count: int, timeout_seconds: float
    ) -> None:
        deadline = time.monotonic() + timeout_seconds
        while True:
            if self.namespace_vector_count(namespace) == expected_count:
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"pgvector namespace validation timed out for {namespace!r}: "
                    f"expected {expected_count} vectors."
                )
            time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))

    def ping(self) -> bool:
        try:
            with self._session() as conn, conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
            return True
        except Exception as exc:  # noqa: BLE001 - readiness probe
            logger.warning("pgvector readiness check failed (%s).", type(exc).__name__)
            return False
