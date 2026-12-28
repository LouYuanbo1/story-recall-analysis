from __future__ import annotations

import pytest
from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph

from story_recall_analysis.data.audit import audit_document
from story_recall_analysis.data.dataset import load_dataset
from story_recall_analysis.data.ingest import parse_document
from story_recall_analysis.paths import DEFAULT_DOCX


@pytest.fixture(scope="module")
def parsed():
    return parse_document(DEFAULT_DOCX)


@pytest.fixture(scope="module")
def resolved():
    return load_dataset()


def _first_text_positions():
    document = Document(DEFAULT_DOCX)
    sequence: list[str] = []
    for child in document.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            sequence.append(Paragraph(child, document).text)
        elif tag == "tbl":
            for row in Table(child, document).rows:
                sequence.extend(cell.text for cell in row.cells)
    return {
        code: next(index for index, text in enumerate(sequence) if code in text)
        for code in ("ЖНВ", "ЯНН")
    }


def test_reference_story_has_three_paragraphs(parsed):
    assert len(parsed.reference.paragraphs) == 3
    assert "Об одиночестве" in parsed.reference.title


def test_participants_and_recalls(parsed):
    assert len(parsed.participants) == 22
    assert sum(len(participant.recalls) for participant in parsed.participants) == 88
    assert all(len(participant.recalls) == 4 for participant in parsed.participants)


def test_timepoint_labels_are_parsed_in_order(parsed):
    participant = parsed.participants[0]
    assert [recall.timepoint for recall in participant.recalls] == [
        "immediate",
        "40min",
        "4h",
        "48h",
    ]


def test_clinical_table(parsed):
    assert len(parsed.clinical) == 22
    record = {row.code: row for row in parsed.clinical}["ЯНН"]
    assert record.source_code == "ЯНН"


def test_current_data_has_one_unmatched_code_pair(parsed):
    audit = audit_document(parsed)
    assert audit.matched_count == 21
    assert audit.clinical_only_codes == ["ЯНН"]
    assert audit.transcript_only_codes == ["ЖНВ"]
    assert audit.raw_clinical_only_codes == ["ЯНН"]
    assert audit.raw_transcript_only_codes == ["ЖНВ"]
    assert audit.missing_or_duplicate_timepoints == {}


def test_group_counts(parsed):
    audit = audit_document(parsed)
    assert audit.participants_by_group == {"1": 11, "2": 11}


def test_first_occurrence_rule_is_satisfied():
    positions = _first_text_positions()
    assert positions["ЖНВ"] < positions["ЯНН"]


def test_alias_resolves_to_first_occurrence_code(resolved):
    audit = audit_document(resolved)
    assert audit.matched_before_alias == 21
    assert audit.matched_count == 22
    assert audit.raw_transcript_only_codes == ["ЖНВ"]
    assert audit.raw_clinical_only_codes == ["ЯНН"]
    assert audit.clinical_aliases_applied == {"ЯНН": "ЖНВ"}
    assert audit.transcript_only_codes == []
    assert audit.clinical_only_codes == []

    record = {row.code: row for row in resolved.clinical}["ЖНВ"]
    assert record.source_code == "ЯНН"
