"""Retrieval-profile registry: builtins plus an optional YAML file.

Resolution order (accelerator plan, section 10): platform hard constraints
(the embedding allowlist, token caps) always win; then the selected
profile's explicit values; anything unset inherits the profile defaults.
A YAML file may add or replace profiles by name, e.g. a client deployment
can ship its own ``config/retrieval-profiles.yaml``.
"""

from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from pydantic import ValidationError

from .config import ConfigurationError
from .domain.profiles import RetrievalProfile, builtin_profiles


def _deep_merge(base: Dict[str, Any], overlay: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_profile_registry(
    path: Optional[Path] = None, *, require_file: bool = False
) -> Dict[str, RetrievalProfile]:
    """Return builtin profiles overlaid with the YAML registry, if present."""
    profiles = builtin_profiles()
    if path is None:
        path = Path("config/retrieval-profiles.yaml")
    if not path.is_file():
        if require_file:
            raise ConfigurationError(f"Retrieval profiles file not found: {path}")
        return profiles

    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Invalid YAML in retrieval profiles file {path}: {exc}") from exc
    if not isinstance(raw, dict) or not isinstance(raw.get("profiles"), dict):
        raise ConfigurationError(
            f"Retrieval profiles file {path} must contain a top-level 'profiles' mapping."
        )

    for name, spec in raw["profiles"].items():
        if not isinstance(spec, dict):
            raise ConfigurationError(f"Profile {name!r} in {path} must be a mapping.")
        payload: Dict[str, Any] = dict(spec)
        explicit_name = payload.get("name", name)
        base_name = payload.pop("extends", None)
        if base_name is not None:
            base = profiles.get(str(base_name))
            if base is None:
                raise ConfigurationError(
                    f"Profile {name!r} in {path} extends unknown profile {base_name!r}."
                )
            payload = _deep_merge(base.model_dump(), payload)
        payload["name"] = explicit_name
        if payload["name"] != name:
            raise ConfigurationError(
                f"Profile key {name!r} does not match its 'name' field {payload['name']!r} in {path}."
            )
        try:
            profiles[name] = RetrievalProfile.model_validate(payload)
        except ValidationError as exc:
            raise ConfigurationError(
                f"Invalid retrieval profile {name!r} in {path}: {exc}"
            ) from exc
    return profiles


def _validate_legacy_model(settings: Any, profile: RetrievalProfile) -> None:
    legacy_model = getattr(settings, "embedding_model", "") or ""
    if legacy_model and legacy_model != profile.embedding.model:
        raise ConfigurationError(
            f"EMBEDDING_MODEL={legacy_model!r} does not match retrieval profile "
            f"{profile.profile_id} (model {profile.embedding.model!r}). "
            "Set EMBEDDING_MODEL to the profile model or choose a matching RETRIEVAL_PROFILE."
        )


def load_profile_by_name(settings: Any, name: str) -> RetrievalProfile:
    """Resolve a named profile (settings default or a per-tenant profile)."""
    registry = load_profile_registry(getattr(settings, "retrieval_profiles_file", None))
    profile = registry.get(name)
    if profile is None:
        available = ", ".join(sorted(registry))
        raise ConfigurationError(
            f"Retrieval profile {name!r} is not registered. Available profiles: {available}."
        )
    _validate_legacy_model(settings, profile)
    return profile


def select_profile(settings: Any) -> RetrievalProfile:
    """Resolve the profile named by ``settings.retrieval_profile``.

    ``settings.embedding_model`` is a legacy override: empty means the
    profile decides; a non-empty mismatch is a hard error rather than a
    silent precedence surprise.
    """
    return load_profile_by_name(
        settings, getattr(settings, "retrieval_profile", "bootstrap-general")
    )
