"""Milestone 12 #1: AgentSpec contract + registry acceptance tests."""

import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from agentic_rag_platform.conformance import (
    assert_agent_spec_contract,
    dummy_agent_spec,
)
from agentic_rag_platform.domain.agents import (
    AgentSpec,
    AgentSpecError,
    AgentStatus,
    BudgetSpec,
    SchemaField,
    compute_checksum,
    validate_transition,
)
from agentic_rag_platform.storage.agents import AgentRegistryStore


class AgentSpecContractTests(unittest.TestCase):
    def test_valid_spec_round_trips_with_stable_checksum(self):
        spec = dummy_agent_spec()
        assert_agent_spec_contract(self, spec)
        self.assertEqual(len(spec.checksum), 64)

    def test_checksum_mismatch_rejected(self):
        spec = dummy_agent_spec()
        tampered = spec.model_dump(mode="json")
        tampered["purpose"] = "Tampered purpose."
        with self.assertRaises(ValidationError):
            AgentSpec.model_validate(tampered)

    def test_unknown_template_rejected(self):
        with self.assertRaises(ValidationError):
            dummy_agent_spec(template_id="freeform_codegen")

    def test_unknown_field_kind_and_enum_rules(self):
        with self.assertRaises(ValidationError):
            dummy_agent_spec(input_schema=[SchemaField(name="x", kind="blob")])
        with self.assertRaises(ValidationError):
            dummy_agent_spec(input_schema=[SchemaField(name="x", kind="enum")])
        with self.assertRaises(ValidationError):
            dummy_agent_spec(input_schema=[SchemaField(name="x", kind="text", enum_values=["a"])])

    def test_raw_model_string_rejected_as_tier(self):
        with self.assertRaises(ValidationError):
            dummy_agent_spec(model_tier="gpt-5.4-mini-2099")

    def test_over_budget_rejected(self):
        with self.assertRaises(ValidationError):
            BudgetSpec(timeout_s=99999.0)
        with self.assertRaises(ValidationError):
            BudgetSpec(tokens=10**9)
        with self.assertRaises(ValidationError):
            BudgetSpec(llm_calls=10**6)

    def test_invalid_source_id_and_duplicates_rejected(self):
        with self.assertRaises(ValidationError):
            dummy_agent_spec(sources=["../etc/passwd"])
        with self.assertRaises(ValidationError):
            dummy_agent_spec(sources=["kb-main", "kb-main"])

    def test_extra_fields_forbidden(self):
        with self.assertRaises(ValidationError):
            dummy_agent_spec(undeclared_field="x")  # type: ignore[call-arg]

    def test_illegal_transitions_reject_deterministically(self):
        for current, target in [
            (AgentStatus.DRAFT, AgentStatus.PUBLISHED),
            (AgentStatus.PUBLISHED, AgentStatus.DRAFT),
            (AgentStatus.REJECTED, AgentStatus.PUBLISHED),
            (AgentStatus.DISABLED, AgentStatus.PUBLISHED),
        ]:
            with self.assertRaises(AgentSpecError):
                validate_transition(current, target)

    def test_legal_lifecycle_walk(self):
        current = AgentStatus.DRAFT
        for target in [
            AgentStatus.VALIDATING,
            AgentStatus.SANDBOX,
            AgentStatus.PENDING_APPROVAL,
            AgentStatus.PUBLISHED,
            AgentStatus.DISABLED,
        ]:
            validate_transition(current, target)
            current = target


class AgentRegistryStoreTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.store = AgentRegistryStore(Path(self._tmp.name) / "agents.sqlite3")
        self.store.init_db()

    def tearDown(self):
        self._tmp.cleanup()

    def test_create_and_read_version(self):
        spec = dummy_agent_spec()
        record = self.store.create_version("tenant-a", spec, created_by="user-1")
        self.assertEqual(record.checksum, spec.checksum)
        fetched = self.store.get_version("tenant-a", "support_qa", "1.0.0")
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched.spec, spec)
        self.assertIsNone(self.store.get_version("tenant-b", "support_qa", "1.0.0"))

    def test_duplicate_version_rejected_immutable(self):
        self.store.create_version("tenant-a", dummy_agent_spec())
        with self.assertRaises(AgentSpecError):
            self.store.create_version("tenant-a", dummy_agent_spec())

    def test_transition_updates_status_and_checksum(self):
        self.store.create_version("tenant-a", dummy_agent_spec())
        updated = self.store.transition(
            "tenant-a", "support_qa", "1.0.0", AgentStatus.VALIDATING, actor="user-2"
        )
        self.assertEqual(updated.status, AgentStatus.VALIDATING)
        self.assertEqual(updated.checksum, compute_checksum(updated.spec))
        with self.assertRaises(AgentSpecError):
            self.store.transition("tenant-a", "support_qa", "1.0.0", AgentStatus.PUBLISHED)

    def test_current_pointer_move_and_unknown_version(self):
        self.store.create_version("tenant-a", dummy_agent_spec())
        self.store.set_current_pointer("tenant-a", "support_qa", "1.0.0")
        self.assertEqual(self.store.get_current_version("tenant-a", "support_qa"), "1.0.0")
        with self.assertRaises(AgentSpecError):
            self.store.set_current_pointer("tenant-a", "support_qa", "9.9.9")

    def test_same_name_versions_coexist_per_tenant(self):
        self.store.create_version("tenant-a", dummy_agent_spec(version="1.0.0"))
        self.store.create_version("tenant-a", dummy_agent_spec(version="1.1.0"))
        self.store.create_version("tenant-b", dummy_agent_spec(version="1.0.0"))
        self.assertEqual(len(self.store.list_versions("tenant-a", "support_qa")), 2)
        self.assertEqual(self.store.list_agents("tenant-a"), ["support_qa"])


if __name__ == "__main__":
    unittest.main()
