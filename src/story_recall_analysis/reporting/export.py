from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..story.graph import StoryGraph
from .plots import (
    plot_idi_scatter,
    plot_retention_curve,
    plot_semantic_drift,
    plot_theme_profiles,
    plot_unit_heatmap,
)
from .report import build_report


def _save_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False)


def write_outputs(
    *,
    tables,
    correlations: pd.DataFrame,
    time_effects: pd.DataFrame,
    time_posthoc: pd.DataFrame,
    graph: StoryGraph,
    output_dir: Path,
    semantic_rule_correlations: pd.DataFrame | None = None,
    theme_correlations: pd.DataFrame | None = None,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    _save_csv(tables.recall, output_dir / "recall_metrics.csv")
    _save_csv(tables.summary, output_dir / "participant_summary.csv")
    _save_csv(tables.units, output_dir / "unit_scores.csv")
    _save_csv(tables.microplots, output_dir / "microplot_scores.csv")
    _save_csv(tables.tags, output_dir / "tag_scores.csv")
    _save_csv(tables.themes, output_dir / "theme_scores.csv")
    _save_csv(tables.theme_summary, output_dir / "theme_summary.csv")
    _save_csv(tables.theme_summary_long, output_dir / "theme_summary_long.csv")
    _save_csv(correlations, output_dir / "correlations.csv")
    _save_csv(time_effects, output_dir / "time_effects.csv")
    _save_csv(time_posthoc, output_dir / "time_posthoc.csv")
    if semantic_rule_correlations is not None:
        _save_csv(
            semantic_rule_correlations,
            output_dir / "semantic_rule_correlations.csv",
        )
    if theme_correlations is not None:
        _save_csv(
            theme_correlations,
            output_dir / "theme_correlations.csv",
        )

    if tables.semantic_recall is not None:
        _save_csv(
            tables.semantic_recall,
            output_dir / "semantic_recall_metrics.csv",
        )
        semantic_columns = [
            column
            for column in tables.summary.columns
            if column == "participant_code"
            or column == "group"
            or column.startswith("gsd_")
        ]
        _save_csv(
            tables.summary[semantic_columns],
            output_dir / "semantic_summary.csv",
        )

    if tables.theme_semantic_recall is not None:
        _save_csv(
            tables.theme_semantic_recall,
            output_dir / "theme_semantic_recall_metrics.csv",
        )

    unit_metadata = pd.DataFrame(
        [
            {
                "unit_id": unit.id,
                "order": unit.order,
                "scene_id": unit.scene,
                "microplot_id": unit.microplot,
                "level": unit.level,
                "weight": unit.weight,
                "title": unit.title,
                "tags": "|".join(unit.tags),
                "required": "|".join(unit.required),
                "optional": "|".join(unit.optional),
                "gate": "|".join(unit.gate),
                "exclude_patterns": "|".join(unit.exclude_patterns),
                "exclude_status": unit.exclude_status,
                "source_quote": unit.source_quote,
                "allow_adjacent": unit.allow_adjacent,
            }
            for unit in sorted(graph.units, key=lambda item: item.order)
        ]
    )
    _save_csv(unit_metadata, output_dir / "unit_metadata.csv")

    plot_retention_curve(tables.recall, figures_dir / "retention_curve.png")
    plot_idi_scatter(tables.summary, correlations, figures_dir / "idi_vs_knoks.png")
    plot_unit_heatmap(tables.units, graph, figures_dir / "unit_retention_heatmap.png")
    plot_theme_profiles(
        tables.themes,
        graph,
        figures_dir / "theme_profiles.png",
    )
    if tables.semantic_recall is not None:
        plot_semantic_drift(
            tables.semantic_recall,
            figures_dir / "semantic_drift.png",
        )

    report_path = output_dir / "report.md"
    report_path.write_text(
        build_report(
            tables,
            correlations,
            time_effects,
            time_posthoc,
            graph,
            semantic_rule_correlations=semantic_rule_correlations,
            theme_correlations=theme_correlations,
        ),
        encoding="utf-8",
    )
    return report_path
