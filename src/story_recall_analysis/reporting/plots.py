from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from ..metrics.timepoints import TIMEPOINT_LABELS_RU, TIMEPOINT_ORDER
from ..story.graph import StoryGraph


def plot_retention_curve(recall: pd.DataFrame, path: Path) -> None:
    series = [
        ("f_abs", "Общая точность", "#1f77b4"),
        ("f_core", "Ядро", "#2ca02c"),
        ("f_detail", "Детали", "#d62728"),
    ]
    figure, axis = plt.subplots(figsize=(7.2, 4.4))
    x = list(range(len(TIMEPOINT_ORDER)))

    for column, label, color in series:
        grouped = (
            recall.groupby("timepoint")[column]
            .agg(["mean", "sem"])
            .reindex(list(TIMEPOINT_ORDER))
        )
        mean = grouped["mean"].to_numpy()
        sem = grouped["sem"].to_numpy()
        axis.errorbar(
            x,
            mean,
            yerr=1.96 * sem,
            marker="o",
            capsize=3,
            color=color,
            label=label,
        )

    axis.set_xticks(
        x, [TIMEPOINT_LABELS_RU[timepoint] for timepoint in TIMEPOINT_ORDER]
    )
    axis.set_ylim(0, 1)
    axis.set_ylabel("Средняя взвешенная точность")
    axis.set_xlabel("Временная точка")
    axis.set_title("Динамика удержания содержания")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def plot_idi_scatter(
    summary: pd.DataFrame,
    correlations: pd.DataFrame,
    path: Path,
) -> None:
    primary = correlations[correlations["is_primary"]].iloc[0]
    figure, axis = plt.subplots(figsize=(6.4, 4.6))

    for group, group_frame in summary.groupby("group"):
        axis.scatter(
            group_frame["knoks_total"],
            group_frame["idi_rel"],
            label=f"Группа {group}",
            alpha=0.8,
        )
    axis.axhline(0, color="black", linewidth=0.8, alpha=0.5)
    axis.set_xlabel("КНОКС, сумма (меньше = тяжелее)")
    axis.set_ylabel("IDI, относительная потеря")
    axis.set_title(
        f"IDI и КНОКС: ρ = {primary['spearman_rho']:.2f}, p = {primary['p_value']:.3f}"
    )
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def plot_unit_heatmap(
    units: pd.DataFrame,
    graph: StoryGraph,
    path: Path,
) -> None:
    order = [unit.id for unit in sorted(graph.units, key=lambda item: item.order)]
    pivot = (
        units.groupby(["unit_id", "timepoint"])["status"]
        .mean()
        .unstack()
        .reindex(index=order, columns=list(TIMEPOINT_ORDER))
    )
    figure, axis = plt.subplots(figsize=(6.6, 6.2))
    image = axis.imshow(pivot.to_numpy(), aspect="auto", vmin=0, vmax=1, cmap="YlGnBu")
    axis.set_xticks(
        range(len(TIMEPOINT_ORDER)),
        [TIMEPOINT_LABELS_RU[timepoint] for timepoint in TIMEPOINT_ORDER],
    )
    axis.set_yticks(range(len(order)), order)
    axis.set_title("Среднее удержание по единицам")
    figure.colorbar(image, ax=axis, label="Средний балл (0–1)")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def plot_semantic_drift(semantic_recall: pd.DataFrame, path: Path) -> None:
    series = [
        ("source_similarity", "Сходство с оригиналом", "#1f77b4"),
        ("relative_retention", "Относительное удержание", "#2ca02c"),
    ]
    figure, axis = plt.subplots(figsize=(7.2, 4.4))
    x = list(range(len(TIMEPOINT_ORDER)))
    for column, label, color in series:
        grouped = (
            semantic_recall.groupby("timepoint")[column]
            .agg(["mean", "sem"])
            .reindex(list(TIMEPOINT_ORDER))
        )
        axis.errorbar(
            x,
            grouped["mean"].to_numpy(),
            yerr=1.96 * grouped["sem"].to_numpy(),
            marker="o",
            capsize=3,
            color=color,
            label=label,
        )
    axis.set_xticks(
        x, [TIMEPOINT_LABELS_RU[timepoint] for timepoint in TIMEPOINT_ORDER]
    )
    axis.set_ylim(0, 1)
    axis.set_ylabel("Среднее значение")
    axis.set_xlabel("Временная точка")
    axis.set_title("Глобальный семантический дрейф")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def plot_theme_profiles(
    themes: pd.DataFrame,
    graph: StoryGraph,
    path: Path,
) -> None:
    order = [theme.id for theme in sorted(graph.themes, key=lambda item: item.order)]
    titles = {theme.id: theme.title for theme in graph.themes}
    pivot = (
        themes.groupby(["theme_id", "timepoint"])["quality"]
        .mean()
        .unstack("timepoint")
        .reindex(index=order, columns=list(TIMEPOINT_ORDER))
    )
    figure, axis = plt.subplots(figsize=(7.4, 4.6))
    x = list(range(len(TIMEPOINT_ORDER)))
    colors = plt.get_cmap("tab10").colors
    for index, theme_id in enumerate(order):
        axis.plot(
            x,
            pivot.loc[theme_id].to_numpy(),
            marker="o",
            linewidth=2,
            markersize=4,
            color=colors[index % len(colors)],
            label=titles[theme_id],
        )
    axis.set_xticks(
        x, [TIMEPOINT_LABELS_RU[timepoint] for timepoint in TIMEPOINT_ORDER]
    )
    axis.set_ylim(0, 1)
    axis.set_xlabel("Временная точка")
    axis.set_ylabel("Средняя полнота темы")
    axis.set_title("Динамика сохранения тем")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False, fontsize=8, ncol=2)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
