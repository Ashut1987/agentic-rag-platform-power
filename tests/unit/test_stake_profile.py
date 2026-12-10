import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from agentic_rag_platform import deployment
from agentic_rag_platform.config import ConfigurationError, PlatformSettings
from agentic_rag_platform.stake_profile import (
    StakeProfile,
    apply_stake_profile,
    load_stake_profile,
    stake_to_env,
)


class StakeProfileTests(unittest.TestCase):
    def test_regulated_preset_forces_email_verified(self):
        stake = StakeProfile.model_validate({"preset": "regulated-enterprise"})
        self.assertTrue(stake.effective()["oidc_require_email_verified"])
        self.assertEqual(stake.effective()["auth_mode"], "oidc")

        with self.assertRaises(ValidationError):
            StakeProfile.model_validate(
                {"preset": "regulated-enterprise", "oidc_require_email_verified": False}
            )

    def test_unknown_preset_and_unknown_keys_rejected(self):
        with self.assertRaises((ValidationError, ValueError)):
            StakeProfile.model_validate({"preset": "no-such-preset"})
        with self.assertRaises(ValidationError):
            StakeProfile.model_validate({"auth_mode": "local", "surprise_key": 1})

    def test_stake_to_env_maps_only_effective_fields(self):
        env = stake_to_env(StakeProfile.model_validate({"preset": "private-pilot"}))
        self.assertEqual(env["DEPLOYMENT_PROFILE"], "accelerator")
        self.assertEqual(env["VECTOR_STORE"], "pgvector")
        self.assertEqual(env["RATE_LIMIT_STORE"], "postgres")
        self.assertEqual(env["OIDC_REQUIRE_EMAIL_VERIFIED"], "false")
        self.assertNotIn("RETRIEVAL_PROFILE", env)

    def test_load_stake_profile_from_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stake.yaml"
            path.write_text(
                "preset: private-pilot\ntenant_daily_token_cap: 12345\n", encoding="utf-8"
            )
            stake = load_stake_profile(path)
        self.assertEqual(stake.effective()["tenant_daily_token_cap"], 12345)
        self.assertEqual(stake.effective()["auth_mode"], "local")

    def test_apply_stake_profile_into_settings_with_hard_validation(self):
        base = PlatformSettings(
            auth_mode="local",
            auth_jwt_secret="x" * 32,
            local_model_api_key="explicit-key",  # pragma: allowlist secret
            postgres_dsn="postgresql://rag_app:pw@postgres:5432/agentic_rag",  # pragma: allowlist secret
        )
        resolved = apply_stake_profile(
            base, StakeProfile.model_validate({"preset": "private-pilot"})
        )
        self.assertEqual(resolved.deployment_profile, "accelerator")
        self.assertEqual(resolved.vector_store_backend, "pgvector")
        self.assertEqual(resolved.rate_limit_requests_per_minute, 120)

        # Hard constraints still win: accelerator + disabled auth refuses.
        bad = StakeProfile.model_validate(
            {"auth_mode": "disabled", "deployment_profile": "accelerator"}
        )
        with self.assertRaises(ConfigurationError):
            apply_stake_profile(base, bad)

    def test_deployment_env_precedence_explicit_env_beats_stake(self):
        stake_env = {"AUTH_MODE": "oidc", "RATE_LIMIT_PER_MINUTE": "300"}
        effective, _ = deployment.build_effective_env(
            {"AUTH_MODE": "local", "LOCAL_MODEL_API_KEY": "pilot-key"},  # pragma: allowlist secret
            stake_env,
        )
        self.assertEqual(effective["AUTH_MODE"], "local")  # explicit env wins
        self.assertEqual(effective["RATE_LIMIT_PER_MINUTE"], "300")  # stake beats generated default
        self.assertEqual(effective["DEPLOYMENT_PROFILE"], "accelerator")  # forced topology wins


if __name__ == "__main__":
    unittest.main()
