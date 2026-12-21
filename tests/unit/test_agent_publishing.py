"""Milestone 12 #6: publish/disable/rollback operations tests.

Lifecycle integration (publish -> invoke -> disable -> invoke denied
-> rollback -> invoke previous), scope/SoD/gate denials, audit trail,
cross-process coherence + startup hydration, and operator CLI parity.
"""

import io
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from agentic_rag_platform.application.agent_publishing import (
    AgentLifecycleService,
    AgentPublicationError,
    hydrate_published_agents,
)
from agentic_rag_platform.application.agents import CompiledAgentRegistry
from agentic_rag_platform.application.workflows import TaskExecutionError, build_task_registry
from agentic_rag_platform.auth.passwords import hash_password
from agentic_rag_platform.auth.service import Principal
from agentic_rag_platform.auth.store import ROLE_SCOPES, AppDbStore
from agentic_rag_platform.conformance import dummy_agent_spec
from agentic_rag_platform.domain.agents import AgentStatus, PromptSpec
from agentic_rag_platform.domain.tasks import AgentInvokeTask
from agentic_rag_platform.storage.agents import AgentRegistryStore

CITATION = {
    "id": "chunk-1",
    "doc_id": "doc-1",
    "doc_version": "v1",
    "source": "kb-main/notes.txt",
    "title": "notes",
    "document_type": "txt",
    "date": "",
    "section": "",
    "chunk_index": 0,
    "content": "The project ends in June.",
    "score": 0.9,
}


class QueryAwareGraph:
    async def ainvoke(self, request):
        if "launch code" in request["query"]:
            return {
                "generation": "I don't have enough evidence in the indexed documents "
                "to answer that reliably.",
                "reranked_documents": [],
                "rejected": True,
            }
        return {"generation": "The project ends in June.", "reranked_documents": [CITATION]}


def _registry():
    return build_task_registry(
        SimpleNamespace(generator_llm=AsyncMock(), critic_llm=SimpleNamespace()),
        QueryAwareGraph(),
        QueryAwareGraph(),
    )


def _spec(name="support_qa", version="1.0.0", **overrides):
    values = {
        "name": name,
        "version": version,
        "template_id": "qa_retrieval",
        "prompt": PromptSpec(template_id="qa_retrieval", parameters={}),
        "sources": ["kb-main"],
        "evaluation": [
            {"id": "case-1", "question": "When does the project end?", "expected_terms": ["June"]},
            {"id": "case-2", "question": "What is the budget?", "expected_terms": []},
            {"id": "case-3", "question": "What is the launch code?", "expected_refusal": True},
        ],
    }
    values.update(overrides)
    return dummy_agent_spec(**values)


class LifecycleBase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Path(self._tmp.name) / "app.sqlite3"
        self.app_store = AppDbStore(self.db)
        self.app_store.init_db()
        self.tenant = self.app_store.create_tenant("acme", "Acme Corp")
        self.app_store.set_active_corpus(self.tenant.id, "ns-1", profile_id="kb-main")
        self.creator = self.app_store.create_user(
            "creator@acme.test", hash_password("creator-password-1")
        )
        self.approver = self.app_store.create_user(
            "admin@acme.test", hash_password("admin-password-1")
        )
        self.reader = self.app_store.create_user(
            "reader@acme.test", hash_password("reader-password-1")
        )
        for user, role in (
            (self.creator, "maintainer"),
            (self.approver, "admin"),
            (self.reader, "reader"),
        ):
            self.app_store.set_membership(user.id, self.tenant.id, role)
        self.agent_store = AgentRegistryStore(self.db, audit_store=self.app_store)
        self.agent_store.init_db()
        self.registry = _registry()
        self.compiled_registry = CompiledAgentRegistry(store=self.agent_store)
        self.service = AgentLifecycleService(
            self.agent_store,
            workflow_registry=self.registry,
            compiled_registry=self.compiled_registry,
            app_store=self.app_store,
        )

    def tearDown(self):
        self._tmp.cleanup()

    def _principal(self, user, role=None):
        memberships = self.app_store.list_memberships(user.id)
        role = role or memberships[0].role
        return Principal(
            user_id=user.id,
            email=user.email,
            tenant_id=self.tenant.id,
            tenant_slug=self.tenant.slug,
            roles=[role],
            scopes=set(ROLE_SCOPES[role]),
            auth_type="jwt",
        )

    def _to_pending(self, spec):
        self.agent_store.create_version(self.tenant.id, spec, created_by=self.creator.id)
        self.agent_store.transition(
            self.tenant.id, spec.name, spec.version, AgentStatus.VALIDATING, actor=self.creator.id
        )
        sandbox_record = self.agent_store.transition(
            self.tenant.id, spec.name, spec.version, AgentStatus.SANDBOX, actor=self.creator.id
        )
        self.agent_store.record_sandbox_run(
            self.tenant.id,
            spec.name,
            spec.version,
            sandbox_record.spec.checksum,
            "passed",
            {"status": "passed"},
            actor=self.creator.id,
        )
        return self.agent_store.transition(
            self.tenant.id,
            spec.name,
            spec.version,
            AgentStatus.PENDING_APPROVAL,
            actor=self.creator.id,
        )

    async def _invoke(self, registry=None, name="support_qa", version="1.0.0"):
        return await (registry or self.registry).execute(
            AgentInvokeTask(
                task_type="agent_invoke",
                agent_name=name,
                agent_version=version,
                input={"query": "When does the project end?"},
            ),
            principal=self._principal(self.reader),
        )


class LifecycleIntegrationTests(LifecycleBase):
    async def test_publish_invoke_disable_rollback_cycle(self):
        approver = self._principal(self.approver)
        self._to_pending(_spec(version="1.0.0"))
        compiled = self.service.publish(self.tenant.id, "support_qa", "1.0.0", approver=approver)
        self.assertEqual(compiled.version, "1.0.0")
        self.assertEqual(
            self.agent_store.get_current_version(self.tenant.id, "support_qa"), "1.0.0"
        )
        response = await self._invoke()
        self.assertEqual(response.result.value["answer"], "The project ends in June.")

        self._to_pending(_spec(version="1.1.0", purpose="Updated support answers."))
        self.service.publish(self.tenant.id, "support_qa", "1.1.0", approver=approver)
        response = await self._invoke(version="1.1.0")
        self.assertEqual(response.status, "completed")
        with self.assertRaises(TaskExecutionError) as caught:
            await self._invoke(version="1.0.0")  # pointer moved: no longer current
        self.assertEqual(caught.exception.status_code, 404)

        self.service.disable(self.tenant.id, "support_qa", "1.1.0", actor=approver)
        with self.assertRaises(TaskExecutionError):
            await self._invoke(version="1.1.0")

        rolled = self.service.rollback(self.tenant.id, "support_qa", actor=approver)
        self.assertEqual(rolled.version, "1.0.0")
        self.assertEqual(
            self.agent_store.get_current_version(self.tenant.id, "support_qa"), "1.0.0"
        )
        response = await self._invoke(version="1.0.0")
        self.assertEqual(response.result.value["answer"], "The project ends in June.")

    async def test_publish_smoke_latency(self):
        # #8 smoke: compile-on-publish completes well inside a generous
        # bound on the fake stack (guards accidental blocking paths).
        import time

        self._to_pending(_spec(version="1.0.0"))
        started = time.perf_counter()
        self.service.publish(
            self.tenant.id,
            "support_qa",
            "1.0.0",
            approver=self._principal(self.approver),
        )
        self.assertLess(time.perf_counter() - started, 10.0)

    async def test_audit_trail_records_publish_and_rollback(self):
        approver = self._principal(self.approver)
        self._to_pending(_spec(version="1.0.0"))
        self.service.publish(self.tenant.id, "support_qa", "1.0.0", approver=approver)
        self._to_pending(_spec(version="1.1.0", purpose="Updated support answers."))
        self.service.publish(self.tenant.id, "support_qa", "1.1.0", approver=approver)
        self.service.rollback(self.tenant.id, "support_qa", actor=approver)

        with closing(sqlite3.connect(self.db)) as conn:
            rows = conn.execute(
                "SELECT action, metadata_json FROM audit_events WHERE tenant_id = ?",
                (self.tenant.id,),
            ).fetchall()
        actions = [row[0] for row in rows]
        self.assertIn("agent.published", actions)
        self.assertIn("agent.rollback", actions)
        self.assertIn("agent.transition", actions)
        published = [json.loads(row[1]) for row in rows if row[0] == "agent.published"]
        self.assertEqual(len(published), 2)
        for entry in published:
            self.assertIn("sandbox_run_id", entry)
            self.assertIn("budget", entry)
            self.assertEqual(len(entry["checksum"]), 64)


class PublishDenialTests(LifecycleBase):
    async def test_scope_denied_for_maintainer_publish(self):
        self._to_pending(_spec())
        maintainer = self._principal(self.reader)  # reader user w/ maintainer mapping below
        maintainer = Principal(
            user_id="other-maintainer",
            email="m@acme.test",
            tenant_id=self.tenant.id,
            tenant_slug="acme",
            roles=["maintainer"],
            scopes=set(ROLE_SCOPES["maintainer"]),
            auth_type="jwt",
        )
        self.assertIn("agents:create", maintainer.scopes)
        self.assertNotIn("agents:publish", maintainer.scopes)
        with self.assertRaises(PermissionError):
            self.service.publish(self.tenant.id, "support_qa", "1.0.0", approver=maintainer)

    async def test_creator_cannot_self_publish(self):
        self._to_pending(_spec())
        self_approver = Principal(
            user_id=self.creator.id,
            email=self.creator.email,
            tenant_id=self.tenant.id,
            tenant_slug="acme",
            roles=["admin"],
            scopes=set(ROLE_SCOPES["admin"]),
            auth_type="jwt",
        )
        with self.assertRaises(AgentPublicationError) as caught:
            self.service.publish(self.tenant.id, "support_qa", "1.0.0", approver=self_approver)
        self.assertIn("separation of duties", str(caught.exception))

    async def test_publish_requires_pending_status(self):
        self.agent_store.create_version(self.tenant.id, _spec(), created_by=self.creator.id)
        with self.assertRaises(AgentPublicationError):
            self.service.publish(
                self.tenant.id, "support_qa", "1.0.0", approver=self._principal(self.approver)
            )

    async def test_publish_rechecks_sandbox_gate(self):
        record = self._to_pending(_spec())
        # A later failed run supersedes the passed evidence.
        self.agent_store.record_sandbox_run(
            self.tenant.id,
            "support_qa",
            "1.0.0",
            record.spec.checksum,
            "failed",
            {"status": "failed"},
            actor=self.creator.id,
        )
        with self.assertRaises(AgentPublicationError):
            self.service.publish(
                self.tenant.id, "support_qa", "1.0.0", approver=self._principal(self.approver)
            )


class DisableRollbackDenialTests(LifecycleBase):
    async def test_disable_requires_scope_and_published_status(self):
        self._to_pending(_spec())
        self.service.publish(
            self.tenant.id,
            "support_qa",
            "1.0.0",
            approver=self._principal(self.approver),
        )
        with self.assertRaises(PermissionError):
            self.service.disable(
                self.tenant.id, "support_qa", "1.0.0", actor=self._principal(self.creator)
            )
        # A rejected version cannot be disabled (lifecycle table:
        # rejected -> draft only). Draft -> disabled is allowed by #1.
        self.agent_store.create_version(
            self.tenant.id, _spec(version="2.0.0"), created_by=self.creator.id
        )
        for target in (AgentStatus.VALIDATING, AgentStatus.REJECTED):
            self.agent_store.transition(
                self.tenant.id, "support_qa", "2.0.0", target, actor=self.creator.id
            )
        with self.assertRaises(AgentPublicationError):
            self.service.disable(
                self.tenant.id,
                "support_qa",
                "2.0.0",
                actor=self._principal(self.approver),
            )

    async def test_rollback_denials(self):
        self._to_pending(_spec(version="1.0.0"))
        self.service.publish(
            self.tenant.id,
            "support_qa",
            "1.0.0",
            approver=self._principal(self.approver),
        )
        with self.assertRaises(PermissionError):
            self.service.rollback(self.tenant.id, "support_qa", actor=self._principal(self.reader))
        with self.assertRaises(AgentPublicationError):
            self.service.rollback(
                self.tenant.id, "support_qa", actor=self._principal(self.approver)
            )
        # Explicit target that is only a draft.
        self.agent_store.create_version(
            self.tenant.id, _spec(version="2.0.0"), created_by=self.creator.id
        )
        with self.assertRaises(AgentPublicationError):
            self.service.rollback(
                self.tenant.id,
                "support_qa",
                actor=self._principal(self.approver),
                target_version="2.0.0",
            )


class HydrationCoherenceTests(LifecycleBase):
    async def test_startup_hydration_and_cross_process_disable_coherence(self):
        self._to_pending(_spec(version="1.0.0"))
        self.service.publish(
            self.tenant.id,
            "support_qa",
            "1.0.0",
            approver=self._principal(self.approver),
        )

        # Simulated worker restart: fresh registries, hydration from DB.
        registry2 = _registry()
        compiled2 = CompiledAgentRegistry(store=self.agent_store)
        self.assertEqual(hydrate_published_agents(registry2, compiled2, self.agent_store), 1)
        response = await self._invoke(registry=registry2)
        self.assertEqual(response.status, "completed")

        # Disable flipped in the DB (as another process would): the
        # store-bound dispatch denies despite the stale compiled entry.
        self.agent_store.transition(
            self.tenant.id,
            "support_qa",
            "1.0.0",
            AgentStatus.DISABLED,
            actor=self.approver.id,
        )
        with self.assertRaises(TaskExecutionError) as caught:
            await self._invoke(registry=registry2)
        self.assertEqual(caught.exception.status_code, 404)


class CliTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Path(self._tmp.name) / "app.sqlite3"
        self.app_store = AppDbStore(self.db)
        self.app_store.init_db()
        self.tenant = self.app_store.create_tenant("acme", "Acme Corp")
        self.app_store.set_active_corpus(self.tenant.id, "ns-1", profile_id="kb-main")
        self.creator = self.app_store.create_user(
            "creator@acme.test", hash_password("creator-password-1")
        )
        self.admin = self.app_store.create_user(
            "admin@acme.test", hash_password("admin-password-1")
        )
        self.app_store.set_membership(self.creator.id, self.tenant.id, "maintainer")
        self.app_store.set_membership(self.admin.id, self.tenant.id, "admin")
        self.agent_store = AgentRegistryStore(self.db, audit_store=self.app_store)
        self.agent_store.init_db()
        self.env = {"APP_DB_FILE": str(self.db), "AUTH_MODE": "disabled"}

    def tearDown(self):
        self._tmp.cleanup()

    def _run_cli(self, *argv):
        from agentic_rag_platform.application.agent_publishing import main

        out = io.StringIO()
        with patch.dict(os.environ, self.env, clear=False):
            with patch.object(sys, "argv", ["agentic-rag-agents", *argv]):
                with redirect_stdout(out):
                    main()
        return out.getvalue()

    def _pending(self, version):
        spec = _spec(version=version)
        self.agent_store.create_version(self.tenant.id, spec, created_by=self.creator.id)
        self.agent_store.transition(
            self.tenant.id, spec.name, version, AgentStatus.VALIDATING, actor=self.creator.id
        )
        sandbox = self.agent_store.transition(
            self.tenant.id, spec.name, version, AgentStatus.SANDBOX, actor=self.creator.id
        )
        self.agent_store.record_sandbox_run(
            self.tenant.id,
            spec.name,
            version,
            sandbox.spec.checksum,
            "passed",
            {"status": "passed"},
            actor=self.creator.id,
        )
        self.agent_store.transition(
            self.tenant.id,
            spec.name,
            version,
            AgentStatus.PENDING_APPROVAL,
            actor=self.creator.id,
        )

    def _publish(self, version):
        service = AgentLifecycleService(
            self.agent_store,
            workflow_registry=_registry(),
            compiled_registry=CompiledAgentRegistry(store=self.agent_store),
            app_store=self.app_store,
        )
        approver = Principal(
            user_id=self.admin.id,
            email=self.admin.email,
            tenant_id=self.tenant.id,
            tenant_slug="acme",
            roles=["admin"],
            scopes=set(ROLE_SCOPES["admin"]),
            auth_type="jwt",
        )
        return service.publish(self.tenant.id, "support_qa", version, approver=approver)

    def test_list_show_disable_rollback(self):
        self._pending("1.0.0")
        self._publish("1.0.0")
        self._pending("1.1.0")
        self._publish("1.1.0")

        out = self._run_cli("--tenant-slug", "acme", "list")
        self.assertIn("support_qa", out)
        self.assertIn("current=1.1.0", out)

        out = self._run_cli("--tenant-slug", "acme", "show", "--name", "support_qa")
        self.assertIn('"template_id": "qa_retrieval"', out)
        self.assertNotIn("Answer tenant support questions", out)  # secret-free summary

        out = self._run_cli(
            "--tenant-slug",
            "acme",
            "disable",
            "--name",
            "support_qa",
            "--version",
            "1.1.0",
            "--actor-email",
            "admin@acme.test",
        )
        self.assertIn("disabled support_qa@1.1.0", out)

        out = self._run_cli(
            "--tenant-slug",
            "acme",
            "rollback",
            "--name",
            "support_qa",
            "--actor-email",
            "admin@acme.test",
        )
        self.assertIn("rolled back support_qa to 1.0.0", out)
        self.assertEqual(
            self.agent_store.get_current_version(self.tenant.id, "support_qa"), "1.0.0"
        )

    def test_cli_disable_scope_denied_exits_2(self):
        self._pending("1.0.0")
        self._publish("1.0.0")
        with self.assertRaises(SystemExit) as caught:
            self._run_cli(
                "--tenant-slug",
                "acme",
                "disable",
                "--name",
                "support_qa",
                "--version",
                "1.0.0",
                "--actor-email",
                "creator@acme.test",
            )
        self.assertEqual(caught.exception.code, 2)
        record = self.agent_store.get_version(self.tenant.id, "support_qa", "1.0.0")
        self.assertEqual(record.status, AgentStatus.PUBLISHED)


if __name__ == "__main__":
    unittest.main()
