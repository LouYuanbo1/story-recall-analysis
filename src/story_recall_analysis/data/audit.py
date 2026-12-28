"""Audit source data integrity and participant code resolution."""

from __future__ import annotations

import json
from collections import Counter

from pydantic import BaseModel

from .dataset import load_dataset
from .ingest import EXPECTED_TIMEPOINTS, ParsedDocument


class DataAudit(BaseModel):
    reference_paragraphs: int
    participant_count: int
    clinical_count: int
    recall_count: int
    participants_by_group: dict[str, int]
    participants_with_all_timepoints: int
    missing_or_duplicate_timepoints: dict[str, list[str]]
    empty_recalls: list[str]
    duplicate_participant_codes: list[str]
    duplicate_clinical_codes: list[str]
    raw_transcript_only_codes: list[str]
    raw_clinical_only_codes: list[str]
    matched_before_alias: int
    clinical_aliases_applied: dict[str, str]
    transcript_only_codes: list[str]
    clinical_only_codes: list[str]
    matched_count: int
    age_group_mismatches: list[str]
    transcripts_by_code: dict[str, dict[str, int]]
    clinical_by_code: dict[str, dict[str, object]]


def _expected_age_range(age_range: str) -> tuple[int, int]:
    left, right = age_range.split("-", maxsplit=1)
    return int(left.strip()), int(right.split()[0])


def audit_document(parsed: ParsedDocument) -> DataAudit:
    transcript_codes = [participant.code for participant in parsed.participants]
    clinical_codes = [record.code for record in parsed.clinical]
    source_clinical_codes = [
        record.source_code or record.code for record in parsed.clinical
    ]

    missing_or_duplicate: dict[str, list[str]] = {}
    transcripts_by_code: dict[str, dict[str, int]] = {}
    empty_recalls: list[str] = []

    for participant in parsed.participants:
        timepoints = [recall.timepoint for recall in participant.recalls]
        counts = Counter(timepoints)

        problems: list[str] = []
        missing = [timepoint for timepoint in EXPECTED_TIMEPOINTS if counts[timepoint] == 0]
        duplicates = sorted(
            timepoint for timepoint, count in counts.items() if count > 1
        )
        if missing:
            problems.append("missing: " + ", ".join(missing))
        if duplicates:
            problems.append("duplicate: " + ", ".join(duplicates))
        if problems:
            missing_or_duplicate[participant.code] = problems

        transcripts_by_code[participant.code] = dict(counts)
        for recall in participant.recalls:
            if not recall.text:
                empty_recalls.append(f"{participant.code}:{recall.timepoint}")

    clinical_by_code: dict[str, dict[str, object]] = {
        record.code: record.model_dump() for record in parsed.clinical
    }

    clinical_aliases_applied = {
        record.source_code: record.code
        for record in parsed.clinical
        if record.source_code and record.source_code != record.code
    }

    matched_codes = sorted(set(transcript_codes) & set(clinical_codes))
    age_group_mismatches: list[str] = []
    for participant in parsed.participants:
        record = clinical_by_code.get(participant.code)
        if record is None:
            continue
        low, high = _expected_age_range(participant.age_range)
        age = int(record["age"])
        if not low <= age <= high:
            age_group_mismatches.append(
                f"{participant.code}: age={age}, group={participant.group} ({participant.age_range})"
            )

    return DataAudit(
        reference_paragraphs=len(parsed.reference.paragraphs),
        participant_count=len(parsed.participants),
        clinical_count=len(parsed.clinical),
        recall_count=sum(len(participant.recalls) for participant in parsed.participants),
        participants_by_group={
            str(group): count
            for group, count in Counter(
                participant.group for participant in parsed.participants
            ).items()
        },
        participants_with_all_timepoints=sum(
            {recall.timepoint for recall in participant.recalls}
            == set(EXPECTED_TIMEPOINTS)
            for participant in parsed.participants
        ),
        missing_or_duplicate_timepoints=missing_or_duplicate,
        empty_recalls=empty_recalls,
        duplicate_participant_codes=[
            code for code, count in Counter(transcript_codes).items() if count > 1
        ],
        duplicate_clinical_codes=[
            code for code, count in Counter(clinical_codes).items() if count > 1
        ],
        raw_transcript_only_codes=sorted(
            set(transcript_codes) - set(source_clinical_codes)
        ),
        raw_clinical_only_codes=sorted(
            set(source_clinical_codes) - set(transcript_codes)
        ),
        matched_before_alias=len(
            set(transcript_codes) & set(source_clinical_codes)
        ),
        clinical_aliases_applied=clinical_aliases_applied,
        transcript_only_codes=sorted(set(transcript_codes) - set(clinical_codes)),
        clinical_only_codes=sorted(set(clinical_codes) - set(transcript_codes)),
        matched_count=len(matched_codes),
        age_group_mismatches=age_group_mismatches,
        transcripts_by_code=transcripts_by_code,
        clinical_by_code=clinical_by_code,
    )


def main() -> None:
    parsed = load_dataset()
    audit = audit_document(parsed)
    print(json.dumps(audit.model_dump(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
