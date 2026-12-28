from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from docx import Document
from pydantic import BaseModel, Field

from ..paths import DEFAULT_DOCX

Timepoint = Literal["immediate", "40min", "4h", "48h"]
EXPECTED_TIMEPOINTS: tuple[Timepoint, ...] = ("immediate", "40min", "4h", "48h")

TIMEPOINT_BY_LETTER: dict[str, Timepoint] = {
    "а": "immediate",
    "б": "40min",
    "в": "4h",
    "г": "48h",
}

CLINICAL_HEADERS: dict[str, str] = {
    "Код пациента": "code",
    "Возраст пациента": "age",
    "КНОКС сумма": "knoks_total",
    "КНОКС субтест №1": "knoks_subtest_1",
    "КНОКС субтест №2": "knoks_subtest_2",
    "Образование": "education",
    "Диагноз по МКБ-10": "diagnosis",
}

GROUP_RE = re.compile(r"^Группа\s+(\d+)\b.*?\(([^)]+)\)", re.IGNORECASE)
PARTICIPANT_CODE_RE = re.compile(r"^[А-ЯЁ]{2,4}$")
TIMEPOINT_RE = re.compile(r"^([абвг])\)\s*(.+)$")


class Recall(BaseModel):
    timepoint: Timepoint
    label: str
    paragraphs: list[str] = Field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(self.paragraphs)


class Participant(BaseModel):
    code: str
    group: int
    age_range: str
    recalls: list[Recall] = Field(default_factory=list)


class ClinicalRecord(BaseModel):
    code: str
    source_code: str | None = None
    age: int
    knoks_total: int
    knoks_subtest_1: int
    knoks_subtest_2: int
    education: str
    diagnosis: str


class ReferenceStory(BaseModel):
    title: str
    paragraphs: list[str]


class ParsedDocument(BaseModel):
    reference: ReferenceStory
    participants: list[Participant]
    clinical: list[ClinicalRecord]


def _clean(text: str) -> str:
    return text.replace("\u00a0", " ").strip()


def _parse_reference(paragraphs: list[str]) -> ReferenceStory:
    heading_index = next(
        (i for i, text in enumerate(paragraphs) if text.casefold() == "исходный текст"),
        None,
    )
    if heading_index is None:
        raise ValueError("Не найден раздел 'Исходный текст'.")

    body = [_clean(text) for text in paragraphs[heading_index + 1 :] if _clean(text)]
    if not body:
        raise ValueError("После раздела 'Исходный текст' нет текста.")

    title = body[0]
    story_paragraphs: list[str] = []
    for text in body[1:]:
        if text.casefold().startswith("группа"):
            break
        story_paragraphs.append(text)

    if not story_paragraphs:
        raise ValueError("Не найден текст исходной истории.")

    return ReferenceStory(title=title, paragraphs=story_paragraphs)


def _parse_clinical_table(document: Document) -> list[ClinicalRecord]:
    if not document.tables:
        raise ValueError("В документе нет таблицы с клиническими данными.")

    table = document.tables[0]
    if not table.rows:
        raise ValueError("Таблица с клиническими данными пуста.")

    headers = [_clean(cell.text) for cell in table.rows[0].cells]
    missing = [header for header in CLINICAL_HEADERS if header not in headers]
    if missing:
        raise ValueError(f"В таблице не найдены столбцы: {missing}")

    records: list[ClinicalRecord] = []
    for row in table.rows[1:]:
        values = {
            CLINICAL_HEADERS[header]: _clean(cell.text)
            for header, cell in zip(headers, row.cells, strict=True)
            if header in CLINICAL_HEADERS
        }
        if not any(values.values()):
            continue
        records.append(
            ClinicalRecord(
                code=values["code"],
                source_code=values["code"],
                age=int(values["age"]),
                knoks_total=int(values["knoks_total"]),
                knoks_subtest_1=int(values["knoks_subtest_1"]),
                knoks_subtest_2=int(values["knoks_subtest_2"]),
                education=values["education"],
                diagnosis=values["diagnosis"],
            )
        )
    return records


def parse_document(path: Path = DEFAULT_DOCX) -> ParsedDocument:
    document = Document(path)
    paragraphs = [_clean(paragraph.text) for paragraph in document.paragraphs]
    reference = _parse_reference(paragraphs)

    group_index = next(
        (i for i, text in enumerate(paragraphs) if GROUP_RE.match(text)),
        None,
    )
    if group_index is None:
        raise ValueError("Не найдено ни одной группы испытуемых.")

    participants: list[Participant] = []
    current_group: int | None = None
    current_group_age_range: str | None = None
    current_participant: Participant | None = None
    current_recall: Recall | None = None

    for paragraph in document.paragraphs[group_index:]:
        text = _clean(paragraph.text)
        if not text:
            continue

        group_match = GROUP_RE.match(text)
        if group_match:
            current_group = int(group_match.group(1))
            current_group_age_range = group_match.group(2).strip()
            current_participant = None
            current_recall = None
            continue

        if paragraph.style.name == "List Paragraph" and PARTICIPANT_CODE_RE.match(text):
            if current_group is None or current_group_age_range is None:
                raise ValueError(f"Код {text!r} встретился до заголовка группы.")
            current_participant = Participant(
                code=text,
                group=current_group,
                age_range=current_group_age_range,
            )
            participants.append(current_participant)
            current_recall = None
            continue

        timepoint_match = TIMEPOINT_RE.match(text)
        if timepoint_match:
            if current_participant is None:
                raise ValueError(
                    f"Метка времени {text!r} встретилась до кода участника."
                )
            current_recall = Recall(
                timepoint=TIMEPOINT_BY_LETTER[timepoint_match.group(1)],
                label=timepoint_match.group(2).strip(),
            )
            current_participant.recalls.append(current_recall)
            continue

        if current_recall is not None:
            current_recall.paragraphs.append(text)

    return ParsedDocument(
        reference=reference,
        participants=participants,
        clinical=_parse_clinical_table(document),
    )
