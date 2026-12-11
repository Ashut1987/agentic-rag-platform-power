"""Source registry contract (Milestone 10 #2).

A `SourceSpec` declares one overlay-owned listing source in secret-free
terms: where to look (listing URLs), which overlay parser worker
handles what is found there (parser identifier), how often to check
(cron schedule), which document types to accept, and whether it is
enabled. The kernel loader validates a sources YAML file and the
M8 scheduler consumes enabled entries by materialising `ingest_source`
jobs idempotently per fire. Site-specific fetching/parsing stays in
overlay workers (see the Item #3 spike); this module never fetches.

Sources file format:

    sources:
      - name: nightly-handbook
        listing_urls: ["https://example.invalid/handbook/index"]
        parser: handbook_listing
        schedule: "0 2 * * *"
        doc_types: ["txt", "pdf"]
        enabled: true
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional
from urllib.parse import urlsplit

import croniter as croniter_module
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..storage.schedules import ScheduledJobRecord, ScheduleStore

_NAME_PATTERN = r"^[a-z][a-z0-9_-]{0,72}$"  # leaves room for the "source-" schedule prefix
_SLUG_PATTERN = r"^[a-z][a-z0-9_-]{0,79}$"
_DOC_TYPE_PATTERN = r"^[a-z0-9]+$"


def _validate_listing_url(value: str) -> str:
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"listing URL must be http(s) with a host: {value!r}")
    if parsed.username or parsed.password:
        raise ValueError(f"listing URL must not embed credentials: {value!r}")
    if parsed.query or parsed.fragment:
        raise ValueError(
            f"listing URL must not carry a query/fragment "
            f"(sources are secret-free; no signed URLs): {value!r}"
        )
    return value


class SourceSpec(BaseModel):
    """One validated overlay listing source (secret-free by construction)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=_NAME_PATTERN)
    listing_urls: List[str] = Field(min_length=1)
    parser: str = Field(pattern=_SLUG_PATTERN)
    schedule: str = Field(min_length=1)
    doc_types: List[str] = Field(default_factory=list)
    enabled: bool = True

    @field_validator("listing_urls")
    @classmethod
    def _urls_are_secret_free(cls, value: List[str]) -> List[str]:
        checked = [_validate_listing_url(url) for url in value]
        if len(set(checked)) != len(checked):
            raise ValueError("listing_urls must be unique within a source")
        return checked

    @field_validator("schedule")
    @classmethod
    def _schedule_is_valid_cron(cls, value: str) -> str:
        try:
            croniter_module.croniter(value, datetime(2026, 1, 1, tzinfo=timezone.utc)).get_next(
                datetime
            )
        except Exception as error:  # noqa: BLE001 - croniter raises several types
            raise ValueError(f"invalid cron schedule {value!r}: {error}") from error
        return value

    @field_validator("doc_types")
    @classmethod
    def _doc_types_are_slugs(cls, value: List[str]) -> List[str]:
        import re

        for doc_type in value:
            if not re.match(_DOC_TYPE_PATTERN, doc_type):
                raise ValueError(f"doc_types entries must be plain extensions: {doc_type!r}")
        return value


class SourcesFile(BaseModel):
    """Top-level sources YAML: exactly one `sources` list."""

    model_config = ConfigDict(extra="forbid")

    sources: List[SourceSpec] = Field(min_length=1)

    @model_validator(mode="after")
    def _names_and_urls_unique(self) -> "SourcesFile":
        names = [source.name for source in self.sources]
        if len(set(names)) != len(names):
            raise ValueError("source names must be unique in a sources file")
        urls = [url for source in self.sources for url in source.listing_urls]
        if len(set(urls)) != len(urls):
            raise ValueError("listing URLs must be unique across all sources")
        return self


def load_sources(path: Path) -> List[SourceSpec]:
    """Load and validate an overlay sources YAML file."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("sources file must be a YAML mapping with a 'sources' list")
    return SourcesFile.model_validate(raw).sources


def schedule_name_for(source_name: str) -> str:
    return f"source-{source_name}"


def register_source_schedules(
    store: ScheduleStore,
    specs: List[SourceSpec],
    *,
    tenant_id: Optional[str] = None,
    tenant_slug: Optional[str] = None,
) -> List[ScheduledJobRecord]:
    """Register enabled sources as schedules (idempotent).

    Each enabled spec becomes one schedule named `source-<name>` with
    cron/task/payload from the spec; disabled entries never schedule.
    Re-registering an existing name+tenant returns the existing record.
    Execution of `ingest_source` jobs lands with the Item #3 spike's
    parser worker — until then materialised jobs wait in the queue /
    fail closed at the registry (unknown task type), never silently.
    """
    records: List[ScheduledJobRecord] = []
    for spec in specs:
        if not spec.enabled:
            continue
        name = schedule_name_for(spec.name)
        existing = store.get_schedule(name, tenant_id)
        if existing is not None:
            records.append(existing)
            continue
        records.append(
            store.create_schedule(
                name=name,
                cron_expr=spec.schedule,
                task_type="ingest_source",
                payload={
                    "task_type": "ingest_source",
                    "source_name": spec.name,
                    "listing_urls": list(spec.listing_urls),
                    "parser": spec.parser,
                    "doc_types": list(spec.doc_types),
                },
                tenant_id=tenant_id,
                tenant_slug=tenant_slug,
            )
        )
    return records
