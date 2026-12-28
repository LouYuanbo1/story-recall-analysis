from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator

from ..paths import DEFAULT_ALIASES
from .ingest import ParsedDocument


class AliasEntry(BaseModel):
    canonical: str
    aliases: list[str] = Field(default_factory=list)
    note: str | None = None

    @field_validator("canonical")
    @classmethod
    def canonical_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("canonical code must not be empty")
        return value


class AliasConfig(BaseModel):
    schema_version: int = 1
    policy: str = "explicit"
    aliases: list[AliasEntry] = Field(default_factory=list)

    def mapping(self) -> dict[str, str]:
        result: dict[str, str] = {}
        for entry in self.aliases:
            for alias in entry.aliases:
                if alias == entry.canonical:
                    continue
                if alias in result:
                    raise ValueError(f"alias {alias!r} is declared more than once")
                result[alias] = entry.canonical
        return result


def load_alias_config(path: Path = DEFAULT_ALIASES) -> AliasConfig:
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    config = AliasConfig.model_validate(payload)
    config.mapping()
    return config


def apply_aliases(parsed: ParsedDocument, config: AliasConfig) -> ParsedDocument:
    mapping = config.mapping()

    clinical = []
    for record in parsed.clinical:
        source_code = record.source_code or record.code
        clinical.append(
            record.model_copy(
                update={
                    "code": mapping.get(source_code, source_code),
                    "source_code": source_code,
                }
            )
        )

    return ParsedDocument(
        reference=parsed.reference,
        participants=parsed.participants,
        clinical=clinical,
    )
