# Agent Studio rehearsal runbook

This runbook rehearses the Governed Agent Studio (Milestone 12) end to
end on a running deployment: create a draft, sandbox it, approve and
publish it as a second person, invoke it as a reader, then disable and
roll back. It complements the [POC demo runbook](./poc-demo.md);
assume that runbook's prerequisites (API, worker, corpus, and model
endpoint reachable) are already satisfied.

Studio changes are control-plane only: publishing or disabling an
agent never restarts services, and published agents execute through
the existing dispatcher/`JobWorker` as `agent_invoke` tasks.

## 1. Prerequisites

- API and worker running (accelerator or demo profile). The worker
  hydrates published agents at startup and lazily on demand, so a
  publisher-side change is visible without restarts.
- Auth enabled (`AUTH_MODE=local` or `oidc`/`hybrid`) with three users
  in one tenant: a **maintainer** (creator), an **admin/owner**
  (approver), and a **reader** (invoker). On the disabled-auth demo
  profile every caller is the anonymous operator: tenant resolution
  needs an `X-Tenant-Id` header or a single-tenant database, and
  publish passes the documented demo break-glass (there is no second
  identity to separate from).
- The tenant has an active corpus/profile whose id is declared as the
  agent's source (the examples below use `kb-main`). Sources outside
  the tenant catalog are rejected deterministically.
- `jq` (or PowerShell equivalents) and the operator CLI available:
  `agentic-rag-agents` is installed with the package.

Export the base URL and obtain tokens (login as each user in turn):

```bash
API=http://127.0.0.1:8000
login() { # email password -> access token
  curl -s -X POST $API/auth/login -H 'Content-Type: application/json' \
    -d "{\"email\":\"$1\",\"password\":\"$2\"}" | jq -r .access_token
}
MAINTAINER=$(login maintainer@acme.test '<password>')
ADMIN=$(login admin@acme.test '<password>')
READER=$(login reader@acme.test '<password>')
```

## 2. Happy-path rehearsal

1. **Create from text (maintainer).** A vague request returns
   clarifying questions and stores nothing; a concrete request returns
   a stored draft:

   ```bash
   curl -s -X POST $API/api/v1/agents -H "Authorization: Bearer $MAINTAINER" \
     -H 'X-Tenant-Id: acme' -H 'Content-Type: application/json' \
     -d '{"text":"make me an agent"}'            # -> clarifying_questions
   curl -s -X POST $API/api/v1/agents -H "Authorization: Bearer $MAINTAINER" \
     -H 'X-Tenant-Id: acme' -H 'Content-Type: application/json' \
     -d '{"text":"Answer support questions about the project from kb-main",
          "template_id":"qa_retrieval"}'          # -> 201 draft support_qa@1.0.0
   ```

   The same flow exists in the UI: **Agent Studio** view → wizard. The
   draft editor saves edits as new draft versions
   (`POST /api/v1/agents/drafts`); versions are immutable once stored.

2. **Validate (maintainer).** `POST /agents/{name}/{version}/validate`
   re-runs the deterministic validator; success moves the version to
   `validating`, failure returns field-level reasons and stays draft.

3. **Sandbox (maintainer).** `POST .../sandbox` compiles the draft in
   the isolated sandbox registry and runs its evaluation cases under
   the hard budget. Inspect the evidence before approving:

   ```bash
   curl -s -X POST $API/api/v1/agents/support_qa/1.0.0/sandbox \
     -H "Authorization: Bearer $MAINTAINER" -H 'X-Tenant-Id: acme'
   curl -s $API/api/v1/agents/support_qa/1.0.0/sandbox \
     -H "Authorization: Bearer $MAINTAINER" -H 'X-Tenant-Id: acme' | jq '{status, totals, cases}'
   ```

   Expect cited answers on answer cases, correct refusals on refusal
   cases, and totals (tokens, latency, cost class). Raw answer text is
   stored only when payload logging is opted in; digests are stored
   otherwise.

4. **Submit (creator only).** `POST .../submit` moves
   `sandbox → pending_approval`. Without a passed sandbox run for this
   exact checksum the store gate returns `409` — that is the gate
   working, not an error to bypass.

5. **Publish (second person).** The creator cannot publish (no
   `agents:publish` scope, and creator≠approver even for admins):

   ```bash
   curl -s -X POST $API/api/v1/agents/support_qa/1.0.0/publish \
     -H "Authorization: Bearer $MAINTAINER" -H 'X-Tenant-Id: acme'   # 403
   curl -s -X POST $API/api/v1/agents/support_qa/1.0.0/publish \
     -H "Authorization: Bearer $ADMIN" -H 'X-Tenant-Id: acme'        # 200 published
   ```

   The UI **Approval queue** shows the same action. Publish compiles
   the agent, flips the current pointer, and audits approver,
   checksum, budget snapshot, and sandbox run id.

6. **Invoke as reader.**

   ```bash
   curl -s -X POST $API/api/v1/tasks -H "Authorization: Bearer $READER" \
     -H 'X-Tenant-Id: acme' -H 'Content-Type: application/json' \
     -d '{"task_type":"agent_invoke","agent_name":"support_qa",
          "agent_version":"1.0.0","input":{"query":"When does the project end?"}}'
   ```

   Readers can read (list/get) only the current published version;
   drafts return `404`. Cross-tenant reads/invocations also return
   `404` — existence is never leaked across tenants.

7. **Usage check (admin/monitor).**
   `GET /api/v1/agents/support_qa/usage` (`monitor:read`) shows calls,
   tokens, latency, refusals, and verifier failures per version.
   Audit rows (`agent.published`, `agent.transition`,
   `agent.rollback`) are in the app DB `audit_events` table.

8. **Disable and roll back.** Publish a second version the same way,
   then:

   ```bash
   curl -s -X POST $API/api/v1/agents/support_qa/1.1.0/disable \
     -H "Authorization: Bearer $ADMIN" -H 'X-Tenant-Id: acme'   # immediate eviction
   # invoke 1.1.0 -> 404 (jobs already executing finish under their leases)
   curl -s -X POST $API/api/v1/agents/support_qa/rollback \
     -H "Authorization: Bearer $ADMIN" -H 'X-Tenant-Id: acme' \
     -H 'Content-Type: application/json' -d '{"to_version":"1.0.0"}'
   # invoke 1.0.0 -> serves again; pointer is the only thing that moved
   ```

   CLI equivalents (actor resolved to tenant role scopes from the app
   DB): `agentic-rag-agents --tenant-slug acme list|show`,
   `... disable --name support_qa --version 1.1.0 --actor-email admin@acme.test`,
   `... rollback --name support_qa --actor-email admin@acme.test`.

## 3. Failure drills

- **Budget exhausted in sandbox:** give a draft a tiny token budget
  (`budget.tokens` small) — the run stops with a `budget_blocked`
  report and remaining cases marked blocked. Submit then returns
  `409` (gate). Fix the budget in a new draft version; never edit the
  sandboxed version in place.
- **Publish denied:** creator self-publish → `409` (separation of
  duties) for an admin-creator, `403` (scope) for a maintainer;
  submit without a passed sandbox run → `409` (gate); draft-editor
  save with a foreign source or injection-marker prompt text → `422`
  with field-level reasons, nothing stored.
- **Rollback drill:** disable the current version, confirm invocation
  is denied, roll back to the prior published version, confirm it
  serves; rolling back to the already-current or a draft version is
  rejected deterministically.
- **Clarifying loop:** deliberately vague creation text returns
  questions and stores nothing — use it to confirm the Creation Agent
  fails safe instead of guessing sources or outputs.

## 4. Evidence and troubleshooting

- Sandbox evidence: `agent_sandbox_runs` in the app DB (report JSON
  linked to the version checksum); latest via
  `GET /agents/{name}/{version}/sandbox`.
- Audit trail: `audit_events` (`agent.version_created`,
  `agent.transition`, `agent.sandbox_run`, `agent.published`,
  `agent.current_pointer`, `agent.rollback`); job events via
  `GET /api/v1/jobs/{id}/events`.
- Worker not seeing a just-published agent: dispatch hydrates lazily
  from the app DB on miss and re-checks coherence per invocation; if
  symptoms persist, restart the worker (startup hydration) and check
  its logs for `Hydrated N published agent(s)` / skipped-hydration
  warnings.
- Demo-profile caveat: with `AUTH_MODE=disabled` there is a single
  anonymous operator, so separation of duties is satisfied by the
  documented break-glass and scopes are `*`. Never use that posture
  beyond loopback development.
