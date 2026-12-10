-- Least-privilege Postgres setup for the pgvector adapter.
--
-- Run ONCE as a superuser/DB owner, from the target database, e.g.:
--   psql -v owner_password='...' -v app_password='...' -f deploy/postgres-init.sql
--
-- Two roles:
--   rag_owner  migration/ingest role: can create the extension objects
--              and DDL (used only while provisioning / ingesting).
--   rag_app    runtime role: DML only on document_chunks, no DDL,
--              no superuser. Used by the API process.
--
-- After the first ingest as rag_owner, grant the app role DML:
--   GRANT SELECT, INSERT, UPDATE, DELETE ON document_chunks TO rag_app;
-- (see deploy/README.md). Passwords are psql variables, never literals
-- to commit; rotate them through your secrets manager in real deploys.

-- psql does not interpolate variables inside DO blocks, so build the
-- CREATE ROLE statements with format() and execute via \gexec.
SELECT format('CREATE ROLE rag_owner LOGIN PASSWORD %L', :'owner_password')
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'rag_owner') \gexec
SELECT format('CREATE ROLE rag_app LOGIN PASSWORD %L', :'app_password')
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'rag_app') \gexec

-- Always converge passwords, so reruns and password rotation work on an
-- existing data volume (CREATE above is create-if-missing only).
SELECT format('ALTER ROLE rag_owner WITH LOGIN PASSWORD %L', :'owner_password') \gexec
SELECT format('ALTER ROLE rag_app WITH LOGIN PASSWORD %L', :'app_password') \gexec

CREATE EXTENSION IF NOT EXISTS vector;

-- Application database connect + schema usage (run against the
-- application database; \gexec expands the current database name).
SELECT format('GRANT CONNECT ON DATABASE %I TO rag_owner, rag_app', current_database()) \gexec
GRANT USAGE ON SCHEMA public TO rag_owner, rag_app;

-- Only the owner role may create objects (tables/indexes via ensure_index).
GRANT CREATE ON SCHEMA public TO rag_owner;

-- Rate-limit counters: provisioned here (owner-run) so the runtime role
-- never needs DDL. The limiter also tolerates denied CREATE TABLE when
-- this table already exists.
CREATE TABLE IF NOT EXISTS rate_hits (
    key_hash TEXT NOT NULL,
    window_start INTEGER NOT NULL,
    count INTEGER NOT NULL,
    PRIMARY KEY (key_hash, window_start)
);
GRANT SELECT, INSERT, UPDATE, DELETE ON rate_hits TO rag_owner, rag_app;
