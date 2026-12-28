from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data.ingest import ParsedDocument
from ..metrics.dynamics import integral_degradation
from ..metrics.timepoints import (
    TIMEPOINT_HOURS,
    TIMEPOINT_LABELS_RU,
    TIMEPOINT_ORDER,
)
from ..story.graph import StoryGraph


@dataclass
class SemanticTables:
    recall: pd.DataFrame
    summary: pd.DataFrame


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.clip(np.dot(left, right), -1.0, 1.0))


def build_semantic_tables(
    parsed: ParsedDocument,
    graph: StoryGraph,
    embedder,
) -> SemanticTables:
    source_text = " ".join(graph.source_paragraphs)
    texts = [source_text]
    ordered_recalls: list[tuple[str, int, str]] = []

    for participant in parsed.participants:
        recalls = {recall.timepoint: recall for recall in participant.recalls}
        missing = [timepoint for timepoint in TIMEPOINT_ORDER if timepoint not in recalls]
        if missing:
            raise ValueError(
                f"participant {participant.code!r} misses timepoints: {missing}"
            )
        for timepoint in TIMEPOINT_ORDER:
            texts.append(recalls[timepoint].text)
            ordered_recalls.append((participant.code, participant.group, timepoint))

    vectors = embedder.encode(texts)
    source_vector = vectors[0]
    recall_vectors = vectors[1:]

    rows: list[dict] = []
    summary_rows: list[dict] = []
    cursor = 0

    for participant in parsed.participants:
        participant_vectors = []
        participant_rows = []
        for timepoint in TIMEPOINT_ORDER:
            vector = recall_vectors[cursor]
            similarity = _cosine(source_vector, vector)
            adjacent_similarity = (
                float("nan")
                if not participant_vectors
                else _cosine(participant_vectors[-1], vector)
            )
            participant_vectors.append(vector)
            row = {
                "participant_code": participant.code,
                "group": participant.group,
                "timepoint": timepoint,
                "timepoint_label": TIMEPOINT_LABELS_RU[timepoint],
                "source_similarity": similarity,
                "absolute_drift": 1.0 - similarity,
                "adjacent_similarity": adjacent_similarity,
            }
            participant_rows.append(row)
            rows.append(row)
            cursor += 1

        similarities = [row["source_similarity"] for row in participant_rows]
        sim0 = similarities[0]
        for row, similarity in zip(participant_rows, similarities, strict=True):
            relative_retention = similarity / sim0 if sim0 > 0 else float("nan")
            row["relative_retention"] = relative_retention
            row["relative_loss"] = 1.0 - relative_retention

        integrals = integral_degradation(similarities)
        x = np.log1p(
            np.asarray([TIMEPOINT_HOURS[timepoint] for timepoint in TIMEPOINT_ORDER])
        )
        y = np.asarray(similarities, dtype=float)
        if np.unique(y).size < 2:
            slope = 0.0
            r2 = float("nan")
        else:
            slope, intercept = np.polyfit(x, y, 1)
            fitted = slope * x + intercept
            residual = float(np.sum((y - fitted) ** 2))
            total = float(np.sum((y - np.mean(y)) ** 2))
            r2 = 1.0 - residual / total if total > 0 else float("nan")

        adjacent = [
            row["adjacent_similarity"]
            for row in participant_rows
            if np.isfinite(row["adjacent_similarity"])
        ]
        summary_rows.append(
            {
                "participant_code": participant.code,
                "group": participant.group,
                "gsd_sim_immediate": similarities[0],
                "gsd_sim_48h": similarities[-1],
                "gsd_mean_similarity": float(np.mean(similarities)),
                "gsd_adjacent_mean": float(np.mean(adjacent)) if adjacent else float("nan"),
                "gsd_idi_rel": integrals["idi_rel"],
                "gsd_idi_abs": integrals["idi_abs"],
                "gsd_final_loss_rel": integrals["final_loss_rel"],
                "gsd_final_loss_abs": integrals["final_loss_abs"],
                "gsd_slope": float(slope),
                "gsd_r2": float(r2),
            }
        )

    return SemanticTables(
        recall=pd.DataFrame(rows),
        summary=pd.DataFrame(summary_rows),
    )
