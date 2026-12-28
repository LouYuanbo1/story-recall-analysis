from __future__ import annotations

from pathlib import Path

from ..paths import DEFAULT_ALIASES, DEFAULT_DOCX
from .aliases import apply_aliases, load_alias_config
from .ingest import ParsedDocument, parse_document


def load_dataset(
    docx_path: Path = DEFAULT_DOCX,
    aliases_path: Path = DEFAULT_ALIASES,
) -> ParsedDocument:
    parsed = parse_document(docx_path)
    return apply_aliases(parsed, load_alias_config(aliases_path))
