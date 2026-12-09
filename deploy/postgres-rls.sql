-- Row-level security for the pgvector chunk table (Milestone 4c).
--
-- Run ONCE as the table owner/superuser AFTER the first ingest has
-- created document_chunks (see deploy/postgres-init.sql):
--   psql -f deploy/postgres-rls.sql
--
-- The runtime role (rag_app) may only touch rows whose namespace equals
-- the per-transaction setting app.tenant_namespace, which PgVectorStore
-- sets on every operation (set_config(..., true) = transaction-local).
-- The owner role (rag_owner) bypasses RLS as table owner (no FORCE),
-- which is intentional for provisioning/pruning; do not use the owner
-- DSN for the API process.

ALTER TABLE document_chunks ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS tenant_isolation ON document_chunks;
CREATE POLICY tenant_isolation ON document_chunks
    FOR ALL
    TO rag_app
    USING (namespace = current_setting('app.tenant_namespace', true))
    WITH CHECK (namespace = current_setting('app.tenant_namespace', true));

-- The runtime role still needs its DML grants (see postgres-init.sql flow):
-- GRANT SELECT, INSERT, UPDATE, DELETE ON document_chunks TO rag_app;
