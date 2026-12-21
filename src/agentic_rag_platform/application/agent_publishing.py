"""Publish / disable / rollback operations (Milestone 12 #6).

The lifecycle service the Studio API (#7) and operator CLI call:
approve -> publish re-validates the draft, re-checks the sandbox gate,
transitions under separation of duties (#2), compiles (#3), flips the
current pointer, and audits approver/checksum/budget/sandbox-run.
Disable evicts the compiled registration immediately in-process and
flips DB status so store-bound dispatch (other processes) denies on
coherence check; in-flight jobs already executing finish under their
claimed leases (no mid-execution cancellation is added — dispatch is
the cutoff point). Rollback moves the pointer to a prior published
version and recompiles it; stored versions are never mutated.

Scope enforcement lives here as defence in depth (the #7 API layer
also gates with `require_scopes`): publish/rollback require
`agents:publish`, disable requires `agents:disable` (owner/admin `*`
in the MVP mapping from #2).
"""

import argparse
import json
import logging
import sys
from contextlib import suppress
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

from ..auth.service import Principal
from ..auth.store import ROLE_SCOPES, AppDbStore
from ..config import load_settings
from ..domain.agents import AgentSpecError, AgentStatus, compute_checksum
from ..storage.agents import AgentRegistryStore
from .agent_creation import enabled_sources_for_tenant, validate_agent_draft
from .agents import (
    AgentCompileError,
    CompiledAgent,
    CompiledAgentRegistry,
    compile_agent,
    get_compiled_agent_registry,
)
from .workflows import build_task_registry

logger = logging.getLogger(__name__)


class AgentPublicationError(ValueError):
    """Deterministic publish/disable/rollback rejection."""

    def __init__(self, message: str, issues: Optional[List[Any]] = None) -> None:
        super().__init__(message)
        self.issues = list(issues or [])


class AgentLifecycleService:
    def __init__(
        self,
        agent_store: AgentRegistryStore,
        *,
        workflow_registry: Any = None,
        compiled_registry: Optional[CompiledAgentRegistry] = None,
        app_store: Optional[AppDbStore] = None,
    ) -> None:
        self.store = agent_store
        self.workflow_registry = workflow_registry
        self._compiled_registry = compiled_registry
        self.app_store = app_store

    @property
    def compiled_registry(self) -> CompiledAgentRegistry:
        if self._compiled_registry is None:
            return get_compiled_agent_registry(store=self.store)
        return self._compiled_registry

    # -- helpers ---------------------------------------------------------------

    @staticmethod
    def _require_scope(principal: Any, scope: str) -> None:
        scopes = set(getattr(principal, "scopes", set()) or set())
        if "*" not in scopes and scope not in scopes:
            raise PermissionError(f"missing scope: {scope}")

    def _record(self, tenant_id: str, name: str, version: str):
        record = self.store.get_version(tenant_id, name, version)
        if record is None:
            raise AgentPublicationError(f"unknown agent version {name}@{version}")
        return record

    def _audit(self, action: str, tenant_id: str, user_id: Optional[str], metadata: dict) -> None:
        if getattr(self.store, "_audit_store", None) is not None:
            self.store._audit(action, tenant_id=tenant_id, user_id=user_id, metadata=metadata)
        elif self.app_store is not None:
            self.app_store.audit(action, tenant_id=tenant_id, user_id=user_id, metadata=metadata)

    def _enabled_sources(self, tenant_id: str, spec: Any) -> set:
        if self.app_store is not None:
            return enabled_sources_for_tenant(self.app_store, tenant_id)
        # No catalog wired: existence check is vacuous against the
        # declared set itself (documented seam; #7 wires the app store).
        return set(spec.sources)

    def _revalidate(self, record) -> None:
        raw = record.spec.model_dump(mode="json")
        raw.pop("checksum", None)
        raw["status"] = "draft"  # lifecycle-managed by store transitions
        result = validate_agent_draft(
            raw,
            tenant_id=record.tenant_id,
            enabled_sources=self._enabled_sources(record.tenant_id, record.spec),
        )
        if not result.ok:
            raise AgentPublicationError("re-validation failed", issues=list(result.issues))

    def _latest_passed_sandbox_run(self, record):
        latest = self.store.latest_sandbox_run(record.tenant_id, record.name, record.version)
        # Sandbox evidence is checksummed at sandbox-status; the record
        # here is pending_approval (status is part of the canonical
        # payload), so recompute the sandbox-status digest to compare.
        sandbox_checksum = compute_checksum(
            record.spec.model_copy(update={"status": AgentStatus.SANDBOX})
        )
        if latest is None or latest.checksum != sandbox_checksum or latest.status != "passed":
            raise AgentPublicationError(
                "publish gate: a passed sandbox run for this version checksum is required"
            )
        return latest

    def _ensure_compiled(self, spec, tenant_id: str, principal: Any) -> CompiledAgent:
        existing = self.compiled_registry.get(tenant_id, spec.name, spec.version)
        if existing is not None:
            return existing
        return compile_agent(
            spec,
            tenant_id,
            principal=principal,
            workflow_registry=self.workflow_registry,
            compiled_registry=self.compiled_registry,
        )

    # -- operations ------------------------------------------------------------

    def publish(
        self,
        tenant_id: str,
        name: str,
        version: str,
        *,
        approver: Any,
        break_glass_reason: Optional[str] = None,
    ) -> CompiledAgent:
        """Approve -> publish: re-validate, gate, transition (SoD),
        compile-on-publish, flip pointer, audit."""
        self._require_scope(approver, "agents:publish")
        if self.workflow_registry is None:
            raise AgentPublicationError("workflow registry required to compile on publish")
        record = self._record(tenant_id, name, version)
        if record.status != AgentStatus.PENDING_APPROVAL:
            raise AgentPublicationError(
                f"cannot publish version in status {record.status.value!r}; "
                "pending_approval required"
            )
        self._revalidate(record)
        latest_run = self._latest_passed_sandbox_run(record)
        approver_id = getattr(approver, "user_id", None)
        try:
            published = self.store.transition(
                tenant_id,
                name,
                version,
                AgentStatus.PUBLISHED,
                actor=approver_id,
                break_glass_reason=break_glass_reason,
            )
        except AgentSpecError as error:
            raise AgentPublicationError(str(error)) from error
        try:
            compiled = compile_agent(
                published.spec,
                tenant_id,
                principal=approver,
                workflow_registry=self.workflow_registry,
                compiled_registry=self.compiled_registry,
            )
        except AgentCompileError as error:
            # Compensate: never leave a published-but-unservable version
            # current. (Pointer has not flipped yet, so nothing serves it.)
            with suppress(AgentSpecError):
                self.store.transition(
                    tenant_id, name, version, AgentStatus.DISABLED, actor=approver_id
                )
            raise AgentPublicationError(f"compile on publish failed: {error}") from error
        self.store.set_current_pointer(tenant_id, name, version, actor=approver_id)
        self._audit(
            "agent.published",
            tenant_id,
            approver_id,
            {
                "agent": name,
                "version": version,
                "checksum": published.spec.checksum,
                "budget": published.spec.budget.model_dump(mode="json"),
                "sandbox_run_id": latest_run.id,
                "break_glass": bool(break_glass_reason),
            },
        )
        return compiled

    def disable(self, tenant_id: str, name: str, version: str, *, actor: Any):
        """Disable one version: DB status flips (other processes deny via
        dispatch coherence) and this process evicts immediately. Jobs
        already executing finish under their claimed leases."""
        self._require_scope(actor, "agents:disable")
        self._record(tenant_id, name, version)
        actor_id = getattr(actor, "user_id", None)
        try:
            updated = self.store.transition(
                tenant_id, name, version, AgentStatus.DISABLED, actor=actor_id
            )
        except AgentSpecError as error:
            raise AgentPublicationError(str(error)) from error
        self.compiled_registry.evict(tenant_id, name, version)
        return updated

    def rollback(
        self,
        tenant_id: str,
        name: str,
        *,
        actor: Any,
        target_version: Optional[str] = None,
    ) -> CompiledAgent:
        """Move the current pointer to a prior published version and
        (re)compile it; stored versions are never mutated."""
        self._require_scope(actor, "agents:publish")
        if self.workflow_registry is None:
            raise AgentPublicationError("workflow registry required to compile on rollback")
        versions = self.store.list_versions(tenant_id, name)
        if not versions:
            raise AgentPublicationError(f"unknown agent {name!r}")
        current = self.store.get_current_version(tenant_id, name)
        if target_version is not None:
            target = next((r for r in versions if r.version == target_version), None)
            if target is None:
                raise AgentPublicationError(f"unknown agent version {name}@{target_version}")
        else:
            candidates = [
                r for r in versions if r.status == AgentStatus.PUBLISHED and r.version != current
            ]
            if not candidates:
                raise AgentPublicationError("no prior published version to roll back to")
            target = candidates[-1]
        if target.status != AgentStatus.PUBLISHED:
            raise AgentPublicationError(
                f"rollback target {name}@{target.version} is not published "
                f"(status {target.status.value!r})"
            )
        if target.version == current:
            raise AgentPublicationError(f"version {target.version} is already current")
        actor_id = getattr(actor, "user_id", None)
        compiled = self._ensure_compiled(target.spec, tenant_id, actor)
        self.store.set_current_pointer(tenant_id, name, target.version, actor=actor_id)
        if current is not None and current != target.version:
            self.compiled_registry.evict(tenant_id, name, current)
        self._audit(
            "agent.rollback",
            tenant_id,
            actor_id,
            {"agent": name, "from": current, "to": target.version},
        )
        return compiled

    def show(self, tenant_id: str, name: str, version: Optional[str] = None) -> Dict[str, Any]:
        """Secret-free operator summary (no prompt/purpose text)."""
        current = self.store.get_current_version(tenant_id, name)
        target_version = version or current
        if target_version is None:
            raise AgentPublicationError(f"unknown agent {name!r}")
        record = self._record(tenant_id, name, target_version)
        spec = record.spec
        return {
            "name": spec.name,
            "version": spec.version,
            "status": record.status.value,
            "checksum": record.checksum,
            "template_id": spec.template_id,
            "sources": list(spec.sources),
            "model_tier": spec.model_tier,
            "budget": spec.budget.model_dump(mode="json"),
            "current_version": current,
            "is_current": current == spec.version,
            "created_by": record.created_by,
        }


def hydrate_published_agents(
    workflow_registry: Any,
    compiled_registry: CompiledAgentRegistry,
    agent_store: AgentRegistryStore,
) -> int:
    """Compile every current published agent (worker startup hydration)."""
    hydrated = 0
    for record in agent_store.list_current_published():
        if compiled_registry.get(record.tenant_id, record.name, record.version) is not None:
            continue
        try:
            compile_agent(
                record.spec,
                record.tenant_id,
                principal=SimpleNamespace(
                    tenant_id=record.tenant_id, user_id=None, tenant_slug=None
                ),
                workflow_registry=workflow_registry,
                compiled_registry=compiled_registry,
            )
            hydrated += 1
        except AgentCompileError as error:
            logger.warning(
                "hydration skipped %s@%s for tenant %s: %s",
                record.name,
                record.version,
                record.tenant_id,
                error,
            )
    return hydrated


# -- operator CLI (agentic-rag-agents) ------------------------------------------


def _actor_principal(app_store: AppDbStore, tenant, email: str) -> Principal:
    user = app_store.get_user_by_email(email)
    if user is None or not user.is_active:
        raise ValueError("actor user not found or inactive")
    memberships = app_store.list_memberships(user.id)
    match = next((m for m in memberships if m.tenant_id == tenant.id), None)
    if match is None:
        raise ValueError("actor is not a member of the requested tenant")
    return Principal(
        user_id=user.id,
        email=user.email,
        tenant_id=tenant.id,
        tenant_slug=tenant.slug,
        roles=[match.role],
        scopes=set(ROLE_SCOPES.get(match.role, set())),
        auth_type="cli",
    )


def _service_for(settings: Any) -> AgentLifecycleService:
    app_store = AppDbStore(settings.app_db_file)
    app_store.init_db()
    agent_store = AgentRegistryStore(settings.app_db_file, audit_store=app_store)
    agent_store.init_db()
    # Throwaway workflow registry: the CLI flips authoritative DB state;
    # running worker processes observe it via dispatch coherence +
    # lazy hydration, so no live execution happens in this process.
    workflow_registry = build_task_registry(SimpleNamespace(), object(), object())
    return AgentLifecycleService(
        agent_store,
        workflow_registry=workflow_registry,
        compiled_registry=CompiledAgentRegistry(store=agent_store),
        app_store=app_store,
    )


def main(argv: Optional[list] = None) -> None:
    parser = argparse.ArgumentParser(description="Governed agent lifecycle operations.")
    parser.add_argument("--tenant-slug", required=True)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    p_show = sub.add_parser("show")
    p_show.add_argument("--name", required=True)
    p_show.add_argument("--version", default=None)
    p_disable = sub.add_parser("disable")
    p_disable.add_argument("--name", required=True)
    p_disable.add_argument("--version", required=True)
    p_disable.add_argument("--actor-email", required=True)
    p_rollback = sub.add_parser("rollback")
    p_rollback.add_argument("--name", required=True)
    p_rollback.add_argument("--to", default=None)
    p_rollback.add_argument("--actor-email", required=True)
    args = parser.parse_args(argv)

    settings = load_settings()
    app_store = AppDbStore(settings.app_db_file)
    app_store.init_db()
    tenant = app_store.get_tenant_by_slug(args.tenant_slug)
    if tenant is None:
        print(f"tenant {args.tenant_slug!r} not found", file=sys.stderr)
        sys.exit(2)
    service = _service_for(settings)
    try:
        if args.command == "list":
            for name in service.store.list_agents(tenant.id):
                current = service.store.get_current_version(tenant.id, name)
                versions = service.store.list_versions(tenant.id, name)
                summary = ",".join(f"{r.version}:{r.status.value}" for r in versions)
                print(f"{name} current={current or '-'} versions={summary}")
        elif args.command == "show":
            print(json.dumps(service.show(tenant.id, args.name, args.version), indent=2))
        elif args.command == "disable":
            actor = _actor_principal(app_store, tenant, args.actor_email)
            service.disable(tenant.id, args.name, args.version, actor=actor)
            print(f"disabled {args.name}@{args.version}")
        elif args.command == "rollback":
            actor = _actor_principal(app_store, tenant, args.actor_email)
            compiled = service.rollback(tenant.id, args.name, actor=actor, target_version=args.to)
            print(f"rolled back {args.name} to {compiled.version}")
    except (AgentPublicationError, AgentSpecError, PermissionError, ValueError) as error:
        print(str(error), file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
