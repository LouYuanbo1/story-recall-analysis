from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data.ingest import ParsedDocument
from ..metrics.dynamics import integral_degradation
from ..metrics.timepoints import (
    TIMEPOINT_LABELS_RU,
    TIMEPOINT_ORDER,
)
from ..nlp.normalize import sentence_spans
from ..story.graph import StoryGraph


@dataclass
class ThemeSemanticTables:
    recall: pd.DataFrame
    summary: pd.DataFrame


def _unit_rows(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return vectors / norms


def build_theme_semantic_tables(
    parsed: ParsedDocument,
    graph: StoryGraph,
    embedder,
) -> ThemeSemanticTables:
    """Measure semantic closeness of each theme to its source fragments.

    For each recall, the score is the strongest cosine similarity between any
    recall sentence and any source quote belonging to the theme.  This is a
    presence-oriented semantic measure; the rule-based theme score separately
    describes completeness.
    """
    references: list[tuple[str, str, str]] = []
    for theme in sorted(graph.themes, key=lambda item: item.order):
        for unit_id in theme.unit_ids:
            unit = graph.units_by_id[unit_id]
            references.append((theme.id, theme.title, unit.source_quote))

    if not references:
        empty_recall = pd.DataFrame(
            columns=[
                "participant_code",
                "group",
                "timepoint",
                "timepoint_label",
                "theme_id",
                "theme_title",
                "theme_semantic_similarity",
            ]
        )
        empty_summary = pd.DataFrame(
            columns=["participant_code", "group"]
        )
        return ThemeSemanticTables(recall=empty_recall, summary=empty_summary)

    recall_meta: list[tuple[str, int, str, str]] = []
    sentence_texts: list[str] = []
    sentence_spans_by_recall: list[tuple[int, int]] = []
    for participant in parsed.participants:
        recalls = {recall.timepoint: recall for recall in participant.recalls}
        missing = [timepoint for timepoint in TIMEPOINT_ORDER if timepoint not in recalls]
        if missing:
            raise ValueError(
                f"participant {participant.code!r} misses timepoints: {missing}"
            )
        for timepoint in TIMEPOINT_ORDER:
            recall = recalls[timepoint]
            sentences = sentence_spans(recall.text) or [recall.text]
            start = len(sentence_texts)
            sentence_texts.extend(sentences)
            end = len(sentence_texts)
            sentence_spans_by_recall.append((start, end))
            recall_meta.append(
                (participant.code, participant.group, timepoint, TIMEPOINT_LABELS_RU[timepoint])
            )

    reference_texts = [reference[2] for reference in references]
    vectors = _unit_rows(
        np.asarray(embedder.encode(reference_texts + sentence_texts), dtype=float)
    )
    reference_vectors = vectors[: len(reference_texts)]
    sentence_vectors = vectors[len(reference_texts) :]

    theme_ids = [theme.id for theme in sorted(graph.themes, key=lambda item: item.order)]
    theme_titles = {
        theme.id: theme.title for theme in graph.themes
    }
    theme_reference_indices: dict[str, list[int]] = {theme_id: [] for theme_id in theme_ids}
    for index, (theme_id, _, _) in enumerate(references):
        theme_reference_indices[theme_id].append(index)

    rows: list[dict] = []
    for meta, (start, end) in zip(
        recall_meta, sentence_spans_by_recall, strict=True
    ):
        participant_code, group, timepoint, timepoint_label = meta
        if end <= start:
            continue
        recall_vectors = sentence_vectors[start:end]
        for theme_id in theme_ids:
            refs = reference_vectors[theme_reference_indices[theme_id]]
            similarity = float(np.max(recall_vectors @ refs.T))
            rows.append(
                {
                    "participant_code": participant_code,
                    "group": group,
                    "timepoint": timepoint,
                    "timepoint_label": timepoint_label,
                    "theme_id": theme_id,
                    "theme_title": theme_titles[theme_id],
                    "theme_semantic_similarity": similarity,
                }
            )

    recall_table = pd.DataFrame(rows)
    summary_rows: list[dict] = []
    if not recall_table.empty:
        for (participant_code, group), participant_frame in recall_table.groupby(
            ["participant_code", "group"], sort=False
        ):
            row = {
                "participant_code": participant_code,
                "group": group,
            }
            for theme_id, frame in participant_frame.groupby(
                "theme_id", sort=False
            ):
                values = (
                    frame.set_index("timepoint")["theme_semantic_similarity"]
                    .reindex(list(TIMEPOINT_ORDER))
                    .to_numpy(dtype=float)
                )
                integrals = integral_degradation(list(values))
                prefix = f"theme_{theme_id}_semantic"
                row[f"{prefix}_immediate"] = float(values[0])
                row[f"{prefix}_48h"] = float(values[-1])
                row[f"{prefix}_mean"] = float(np.nanmean(values))
                row[f"{prefix}_delta"] = float(values[0] - values[-1])
                row[f"{prefix}_idi_rel"] = integrals["idi_rel"]
                row[f"{prefix}_idi_abs"] = integrals["idi_abs"]
            summary_rows.append(row)
    summary_table = pd.DataFrame(summary_rows)
    return ThemeSemanticTables(recall=recall_table, summary=summary_table)
