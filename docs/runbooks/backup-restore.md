# Backup and restore runbook

What must be backed up, in priority order:

| Store | Contents | Backup method |
|---|---|---|
| App DB (`APP_DB_FILE`, or Postgres) | Tenants, users (Argon2 hashes), API keys (hashes), jobs, profiles, active corpus | `sqlite3 .state/app.sqlite3 ".backup backup/app-YYYYMMDD.sqlite3"` or `pg_dump -Fc` |
| Telemetry DB (`TELEMETRY_DB_FILE`) | Request metadata only (90-day retention) | Optional; loss is acceptable, or same sqlite backup |
| Vector store | Pinecone (managed — use Pinecone backup/export where available) or pgvector table | pgvector: `pg_dump -t document_chunks`; Pinecone: re-ingest from source documents (below) |
| Source documents (`data_source/`, git-ignored) | The only ground truth for re-ingestion | Normal file backup / object storage versioning |

## App DB backup (SQLite, local POC)

```powershell
New-Item -ItemType Directory -Force backup | Out-Null
.\.venv\Scripts\python.exe -c "import sqlite3; src=sqlite3.connect('.state/app.sqlite3'); dst=sqlite3.connect('backup/app.sqlite3'); src.backup(dst); dst.close(); src.close(); print('backup written')"
```

Stop or quiesce the API/worker first for a consistent file, or use the
online-backup API as above (safe while running).

## Postgres backup (pgvector deployments)

```powershell
pg_dump -Fc -h <host> -U rag_owner -d <db> -f backup_agentic_rag.dump
# Restore:
pg_restore -h <host> -U postgres -d <db> --clean backup_agentic_rag.dump
```

Test restores quarterly into a scratch database; an untested backup is a hope, not a backup.

## Vector store recovery by re-ingestion

If the vector store is lost but source documents survive, rebuild:

```powershell
$env:EMBEDDING_MODEL=""
agentic-rag-ingest                       # global corpus
agentic-rag-ingest --tenant-slug acme   # per-tenant corpus
```

Re-ingestion is deterministic (stable chunk IDs from doc/version/content
hashes) and promotes through a staging namespace, so a failed rebuild
never destroys the previous active corpus.

## Secrets inventory (never back up into git)

- `PINECONE_API_KEY`, `POSTGRES_DSN` (contains password), `AUTH_JWT_SECRET`,
  `MONITORING_API_KEY` — store in your secrets manager, not in backups
  committed anywhere. Losing `AUTH_JWT_SECRET` invalidates outstanding
  access tokens (users re-login; API keys in DB are unaffected).

## Retention notes

- Telemetry: 90 days (built-in prune).
- Terminal job payloads/results: scrubbed after `JOB_PAYLOAD_RETENTION_DAYS`
  (worker-enforced); job rows themselves (status/counts) persist for audit.
- Superseded vector namespaces: reclaim with `agentic-rag-prune-namespaces`.
