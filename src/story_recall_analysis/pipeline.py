from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .data.ingest import ParsedDocument
from .metrics.dynamics import integral_degradation
from .metrics.retention import microplot_scores, score_units, tag_scores
from .metrics.themes import theme_scores
from .metrics.timepoints import TIMEPOINT_LABELS_RU, TIMEPOINT_ORDER
from .nlp.matching import ConceptMatcher, match_units
from .nlp.normalize import (
    auxiliary_stats,
    content_lemmas,
    normalize_sentences,
)
from .story.graph import StoryGraph


@dataclass
class AnalysisTables:
    recall: pd.DataFrame
    units: pd.DataFrame
    microplots: pd.DataFrame
    tags: pd.DataFrame
    themes: pd.DataFrame
    summary: pd.DataFrame
    theme_summary: pd.DataFrame
    theme_summary_long: pd.DataFrame
    semantic_recall: pd.DataFrame | None = None
    theme_semantic_recall: pd.DataFrame | None = None
    embedding_model: str | None = None


def build_tables(
    parsed: ParsedDocument,
    graph: StoryGraph,
    *,
    embedder=None,
) -> AnalysisTables:
    source_text = " ".join(graph.source_paragraphs)
    source_lemmas = set(content_lemmas(source_text))
    clinical_by_code = {record.code: record for record in parsed.clinical}
    matcher = ConceptMatcher(graph)
    unit_by_id = graph.units_by_id
    microplot_by_id = {item.id: item for item in graph.microplots}
    scene_by_id = {item.id: item for item in graph.scenes}
    theme_by_id = graph.themes_by_id

    recall_rows: list[dict] = []
    unit_rows: list[dict] = []
    microplot_rows: list[dict] = []
    tag_rows: list[dict] = []
    theme_rows: list[dict] = []

    for participant in parsed.participants:
        clinical = clinical_by_code.get(participant.code)
        if clinical is None:
            raise ValueError(f"no clinical row for participant {participant.code!r}")

        recalls = {recall.timepoint: recall for recall in participant.recalls}
        missing = [timepoint for timepoint in TIMEPOINT_ORDER if timepoint not in recalls]
        if missing:
            raise ValueError(
                f"participant {participant.code!r} misses timepoints: {missing}"
            )

        for timepoint in TIMEPOINT_ORDER:
            recall = recalls[timepoint]
            sentences = normalize_sentences(recall.text)
            matches = match_units(sentences, graph, matcher=matcher)
            scores = score_units(matches, graph)
            aux = auxiliary_stats(recall.text)
            recall_lemmas = content_lemmas(recall.text)
            recall_lemma_set = set(recall_lemmas)
            lexical_coverage = (
                len(source_lemmas & recall_lemma_set) / len(source_lemmas)
                if source_lemmas
                else 0.0
            )
            lexical_precision = (
                len(source_lemmas & recall_lemma_set) / len(recall_lemma_set)
                if recall_lemma_set
                else 0.0
            )
            word_count = aux["word_count"]

            recall_rows.append(
                {
                    "participant_code": participant.code,
                    "group": participant.group,
                    "timepoint": timepoint,
                    "timepoint_label": TIMEPOINT_LABELS_RU[timepoint],
                    "f_abs": scores.weighted_quality,
                    "f_core": scores.core_quality,
                    "f_background": scores.background_quality,
                    "f_detail": scores.detail_quality,
                    "f_strict": scores.strict_quality,
                    "f_lenient": scores.lenient_quality,
                    "full_share": scores.full_share,
                    "partial_share": scores.partial_share,
                    "absent_share": scores.absent_share,
                    "full_count": scores.full_count,
                    "partial_count": scores.partial_count,
                    "absent_count": scores.absent_count,
                    "lexical_coverage": lexical_coverage,
                    "lexical_precision": lexical_precision,
                    "content_word_count": len(recall_lemmas),
                    "sentence_count": len(sentences),
                    "word_count": word_count,
                    "filler_count": aux["filler_count"],
                    "meta_memory_count": aux["meta_memory_count"],
                    "filler_rate": (
                        100.0 * aux["filler_count"] / word_count if word_count else 0.0
                    ),
                    "meta_memory_rate": (
                        100.0 * aux["meta_memory_count"] / word_count
                        if word_count
                        else 0.0
                    ),
                }
            )

            for match in matches:
                unit = unit_by_id[match.unit_id]
                microplot = microplot_by_id[unit.microplot]
                scene = scene_by_id[microplot.scene]
                unit_rows.append(
                    {
                        "participant_code": participant.code,
                        "group": participant.group,
                        "timepoint": timepoint,
                        "timepoint_label": TIMEPOINT_LABELS_RU[timepoint],
                        "unit_id": unit.id,
                        "unit_order": unit.order,
                        "scene_id": scene.id,
                        "scene_title": scene.title,
                        "microplot_id": microplot.id,
                        "microplot_title": microplot.title,
                        "level": unit.level,
                        "weight": unit.weight,
                        "unit_title": unit.title,
                        "status": match.status,
                        "status_label": match.status_label,
                        "required_count": len(unit.required),
                        "matched_required_count": len(match.matched_required),
                        "matched_required": "|".join(match.matched_required),
                        "matched_optional": "|".join(match.matched_optional),
                        "missing_required": "|".join(match.missing_required),
                        "sentence_index": match.sentence_index,
                        "window_size": match.window_size,
                        "matched_sentence": match.matched_sentence,
                    }
                )

            for microplot_score in microplot_scores(matches, graph):
                microplot = microplot_by_id[microplot_score.microplot_id]
                microplot_rows.append(
                    {
                        "participant_code": participant.code,
                        "group": participant.group,
                        "timepoint": timepoint,
                        "timepoint_label": TIMEPOINT_LABELS_RU[timepoint],
                        "microplot_id": microplot.id,
                        "microplot_order": microplot.order,
                        "microplot_title": microplot.title,
                        "scene_id": microplot.scene,
                        "quality": microplot_score.quality,
                        "full_share": microplot_score.full_share,
                        "partial_share": microplot_score.partial_share,
                        "absent_share": microplot_score.absent_share,
                    }
                )

            for tag_score in tag_scores(matches, graph):
                tag_rows.append(
                    {
                        "participant_code": participant.code,
                        "group": participant.group,
                        "timepoint": timepoint,
                        "timepoint_label": TIMEPOINT_LABELS_RU[timepoint],
                        "tag": tag_score.tag,
                        "quality": tag_score.quality,
                        "weight": tag_score.weight,
                    }
                )

            for theme_score in theme_scores(matches, graph):
                theme = theme_by_id[theme_score.theme_id]
                theme_rows.append(
                    {
                        "participant_code": participant.code,
                        "group": participant.group,
                        "timepoint": timepoint,
                        "timepoint_label": TIMEPOINT_LABELS_RU[timepoint],
                        "theme_id": theme.id,
                        "theme_order": theme.order,
                        "theme_title": theme.title,
                        "unit_count": len(theme.unit_ids),
                        "quality": theme_score.quality,
                        "full_share": theme_score.full_share,
                        "partial_share": theme_score.partial_share,
                        "absent_share": theme_score.absent_share,
                        "presence_share": theme_score.presence_share,
                        "present": theme_score.present,
                    }
                )

    recall = pd.DataFrame(recall_rows)
    units = pd.DataFrame(unit_rows)
    microplots = pd.DataFrame(microplot_rows)
    tags = pd.DataFrame(tag_rows)
    themes = pd.DataFrame(theme_rows)
    summary = _build_summary(recall, parsed.clinical)
    theme_summary = _build_theme_summary(themes, parsed.clinical)
    theme_summary_long = _build_theme_summary_long(themes)

    semantic_recall = None
    theme_semantic_recall = None
    embedding_model = None
    if embedder is not None:
        from .semantic.drift import build_semantic_tables

        semantic = build_semantic_tables(parsed, graph, embedder)
        summary = summary.merge(
            semantic.summary,
            on=["participant_code", "group"],
            how="left",
            validate="one_to_one",
        )
        semantic_recall = semantic.recall
        from .semantic.themes import build_theme_semantic_tables

        theme_semantic = build_theme_semantic_tables(parsed, graph, embedder)
        theme_summary = theme_summary.merge(
            theme_semantic.summary,
            on=["participant_code", "group"],
            how="left",
            validate="one_to_one",
        )
        theme_semantic_recall = theme_semantic.recall
        embedding_model = getattr(embedder, "model_name", None)

    return AnalysisTables(
        recall=recall,
        units=units,
        microplots=microplots,
        tags=tags,
        themes=themes,
        summary=summary,
        theme_summary=theme_summary,
        theme_summary_long=theme_summary_long,
        semantic_recall=semantic_recall,
        theme_semantic_recall=theme_semantic_recall,
        embedding_model=embedding_model,
    )


def _build_theme_summary(themes: pd.DataFrame, clinical) -> pd.DataFrame:
    clinical_by_code = {record.code: record for record in clinical}
    rows: list[dict] = []
    if themes.empty:
        return pd.DataFrame()

    for participant_code, participant_frame in themes.groupby(
        "participant_code", sort=False
    ):
        clinical_row = clinical_by_code[participant_code]
        row = {
            "participant_code": participant_code,
            "group": int(participant_frame.iloc[0]["group"]),
            "age": clinical_row.age,
            "education": clinical_row.education,
            "diagnosis": clinical_row.diagnosis,
            "knoks_total": clinical_row.knoks_total,
            "knoks_subtest_1": clinical_row.knoks_subtest_1,
            "knoks_subtest_2": clinical_row.knoks_subtest_2,
        }
        for theme_id, theme_frame in participant_frame.groupby(
            "theme_id", sort=False
        ):
            values = (
                theme_frame.set_index("timepoint")["quality"]
                .reindex(list(TIMEPOINT_ORDER))
                .to_numpy(dtype=float)
            )
            integrals = integral_degradation(list(values))
            prefix = f"theme_{theme_id}"
            row[f"{prefix}_f0"] = float(values[0])
            row[f"{prefix}_f3"] = float(values[-1])
            row[f"{prefix}_mean"] = float(values.mean())
            row[f"{prefix}_idi_rel"] = integrals["idi_rel"]
            row[f"{prefix}_idi_abs"] = integrals["idi_abs"]
        rows.append(row)
    return pd.DataFrame(rows)


def _build_theme_summary_long(themes: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    if themes.empty:
        return pd.DataFrame(
            columns=[
                "participant_code",
                "group",
                "theme_id",
                "theme_title",
                "theme_f0",
                "theme_f3",
                "theme_mean",
                "theme_idi_rel",
                "theme_idi_abs",
            ]
        )

    for (participant_code, group, theme_id), frame in themes.groupby(
        ["participant_code", "group", "theme_id"], sort=False
    ):
        values = (
            frame.set_index("timepoint")["quality"]
            .reindex(list(TIMEPOINT_ORDER))
            .to_numpy(dtype=float)
        )
        integrals = integral_degradation(list(values))
        rows.append(
            {
                "participant_code": participant_code,
                "group": group,
                "theme_id": theme_id,
                "theme_title": frame.iloc[0]["theme_title"],
                "theme_f0": float(values[0]),
                "theme_f3": float(values[-1]),
                "theme_mean": float(values.mean()),
                "theme_idi_rel": integrals["idi_rel"],
                "theme_idi_abs": integrals["idi_abs"],
            }
        )
    return pd.DataFrame(rows)


def _build_summary(recall: pd.DataFrame, clinical) -> pd.DataFrame:
    clinical_by_code = {record.code: record for record in clinical}
    rows: list[dict] = []

    for participant_code, group in recall.groupby("participant_code", sort=False):
        group_df = group.set_index("timepoint")
        if not set(TIMEPOINT_ORDER).issubset(group_df.index):
            continue

        f_values = [float(group_df.loc[t, "f_abs"]) for t in TIMEPOINT_ORDER]
        core_values = [float(group_df.loc[t, "f_core"]) for t in TIMEPOINT_ORDER]
        background_values = [
            float(group_df.loc[t, "f_background"]) for t in TIMEPOINT_ORDER
        ]
        detail_values = [float(group_df.loc[t, "f_detail"]) for t in TIMEPOINT_ORDER]
        strict_values = [float(group_df.loc[t, "f_strict"]) for t in TIMEPOINT_ORDER]
        lenient_values = [float(group_df.loc[t, "f_lenient"]) for t in TIMEPOINT_ORDER]
        integrals = integral_degradation(f_values)
        core_integrals = integral_degradation(core_values)
        detail_integrals = integral_degradation(detail_values)
        background_integrals = integral_degradation(background_values)
        strict_integrals = integral_degradation(strict_values)
        clinical_row = clinical_by_code[participant_code]

        rows.append(
            {
                "participant_code": participant_code,
                "group": int(group_df.iloc[0]["group"]),
                "age": clinical_row.age,
                "education": clinical_row.education,
                "diagnosis": clinical_row.diagnosis,
                "knoks_total": clinical_row.knoks_total,
                "knoks_subtest_1": clinical_row.knoks_subtest_1,
                "knoks_subtest_2": clinical_row.knoks_subtest_2,
                "f0_abs": f_values[0],
                "f3_abs": f_values[-1],
                "f3_background": background_values[-1],
                "f3_strict": strict_values[-1],
                "f3_lenient": lenient_values[-1],
                "f0_core": core_values[0],
                "f3_core": core_values[-1],
                "f0_detail": detail_values[0],
                "f3_detail": detail_values[-1],
                "mean_f_abs": float(group_df["f_abs"].mean()),
                "mean_f_core": float(group_df["f_core"].mean()),
                "mean_f_detail": float(group_df["f_detail"].mean()),
                "f_drop_abs": f_values[0] - f_values[-1],
                "final_loss_rel": integrals["final_loss_rel"],
                "final_loss_abs": integrals["final_loss_abs"],
                "final_loss_core_rel": core_integrals["final_loss_rel"],
                "final_loss_detail_rel": detail_integrals["final_loss_rel"],
                "idi_rel": integrals["idi_rel"],
                "idi_abs": integrals["idi_abs"],
                "idi_core": core_integrals["idi_rel"],
                "idi_detail": detail_integrals["idi_rel"],
                "idi_background": background_integrals["idi_rel"],
                "idi_strict": strict_integrals["idi_rel"],
                "partial_share_mean": float(group_df["partial_share"].mean()),
                "lexical_coverage_mean": float(group_df["lexical_coverage"].mean()),
                "word_count_mean": float(group_df["word_count"].mean()),
                "filler_rate_mean": float(group_df["filler_rate"].mean()),
                "meta_memory_rate_mean": float(group_df["meta_memory_rate"].mean()),
            }
        )

    return pd.DataFrame(rows)
