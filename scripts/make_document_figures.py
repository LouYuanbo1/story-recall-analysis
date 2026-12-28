from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from story_recall_analysis.metrics.timepoints import (
    TIMEPOINT_LABELS_RU,
    TIMEPOINT_ORDER,
)
from story_recall_analysis.story.graph import load_story_graph

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = PROJECT_ROOT / "outputs"
COMPARISON = PROJECT_ROOT / "outputs_rubert_tiny2"
DESTINATION = OUTPUTS / "document_figures"
WORD_DESTINATION = DESTINATION / "word"

INK = "#25313B"
MUTED = "#6C757D"
GRID = "#E6E1D8"
TOTAL = "#1F5A7A"
CORE = "#2E8B57"
DETAIL = "#C15B4A"
SEMANTIC = "#7B61A8"
RUBERT = "#D9A441"
PRIMARY = "#B84A3E"
CONTROL = "#7A7A7A"

MICROPLOT_LABELS = {
    "mp1": "Обряд посвящения",
    "mp2": "Ночь с завязанными глазами",
    "mp3": "Ночное испытание",
    "mp4": "Утро и снятие повязки",
    "mp5": "Отец охраняет сына",
}
GROUP_LABELS = {
    1: "18–33 года",
    2: "34–44 года",
}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.edgecolor": "#7F8A93",
            "axes.linewidth": 0.7,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "legend.frameon": False,
            "svg.fonttype": "path",
        }
    )


def _clean_axis(axis) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.yaxis.grid(True, color=GRID, linewidth=0.8, alpha=0.9)
    axis.xaxis.grid(False)
    axis.set_axisbelow(True)
    axis.tick_params(length=0, labelsize=9.5)


def _time_axis(axis) -> None:
    axis.set_xticks(
        range(len(TIMEPOINT_ORDER)),
        [TIMEPOINT_LABELS_RU[timepoint] for timepoint in TIMEPOINT_ORDER],
    )
    axis.set_xlim(-0.18, len(TIMEPOINT_ORDER) - 0.82)


def _mean_ci(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    grouped = (
        frame.groupby("timepoint")[column]
        .agg(["mean", "sem"])
        .reindex(list(TIMEPOINT_ORDER))
    )
    grouped["ci_low"] = grouped["mean"] - 1.96 * grouped["sem"]
    grouped["ci_high"] = grouped["mean"] + 1.96 * grouped["sem"]
    return grouped


def _footnote(figure, text: str) -> None:
    figure.text(
        0.01,
        0.01,
        text,
        ha="left",
        va="bottom",
        fontsize=8.2,
        color=MUTED,
    )


def _save(figure, stem: str, destination: Path = DESTINATION) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "svg"):
        figure.savefig(
            destination / f"{stem}.{suffix}",
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.12,
            facecolor="white",
        )
    plt.close(figure)


def figure_retention() -> None:
    recall = pd.read_csv(OUTPUTS / "recall_metrics.csv")
    series = [
        ("f_abs", "F общая, весь рассказ", TOTAL),
        ("f_core", "F ядро, основные события", CORE),
        ("f_detail", "F детали, подробности", DETAIL),
    ]
    figure, axis = plt.subplots(figsize=(7.4, 4.5))
    _clean_axis(axis)
    x = np.arange(len(TIMEPOINT_ORDER))

    for column, label, color in series:
        grouped = _mean_ci(recall, column)
        axis.fill_between(
            x,
            grouped["ci_low"],
            grouped["ci_high"],
            color=color,
            linewidth=0,
            alpha=0.13,
        )
        axis.plot(
            x,
            grouped["mean"],
            marker="o",
            markersize=5.2,
            linewidth=2.2,
            color=color,
            label=label,
            zorder=3,
        )

    _time_axis(axis)
    axis.set_ylim(0, 1)
    axis.set_xlabel("Время после прочтения")
    axis.set_ylabel("Доля сохранённой информации (0–1)")
    axis.set_title("Сохранение информации рассказа с течением времени", loc="left", pad=14)
    axis.legend(
        loc="upper right",
        ncol=2,
        fontsize=8.8,
        handlelength=1.5,
        columnspacing=1.0,
        labelspacing=0.5,
    )
    _footnote(
        figure,
        "1 — вся информация сохранена, 0 — ничего не сохранено; "
        "среднее и 95% доверительный интервал; n = 22.",
    )
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    _save(figure, "fig1_retention_dynamics")


def figure_microplots() -> None:
    microplots = pd.read_csv(OUTPUTS / "microplot_scores.csv")
    pivot = (
        microplots.groupby(
            ["microplot_id", "microplot_title", "microplot_order", "timepoint"],
            sort=False,
        )["quality"]
        .mean()
        .unstack("timepoint")
        .reindex(columns=list(TIMEPOINT_ORDER))
        .reset_index()
        .sort_values("microplot_order")
    )
    labels = [
        f"{item}, {MICROPLOT_LABELS[item]}"
        for item in pivot["microplot_id"]
    ]
    values = pivot[list(TIMEPOINT_ORDER)].to_numpy()

    cmap = LinearSegmentedColormap.from_list(
        "fidelity",
        ["#F6F1E7", "#D6C6A8", "#96B6A6", "#3C7F89", "#173F5F"],
    )
    figure, axis = plt.subplots(figsize=(7.6, 4.6))
    image = axis.imshow(values, aspect="auto", vmin=0, vmax=1, cmap=cmap)

    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            value = values[row, column]
            axis.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=11,
                fontweight="bold",
                color="white" if value > 0.58 else "#263238",
            )

    axis.set_xticks(
        range(len(TIMEPOINT_ORDER)),
        [TIMEPOINT_LABELS_RU[timepoint] for timepoint in TIMEPOINT_ORDER],
    )
    axis.set_yticks(range(len(labels)), labels)
    axis.tick_params(length=0, labelsize=10)
    axis.set_title("Сохранение эпизодов рассказа", loc="left", pad=14)
    colorbar = figure.colorbar(image, ax=axis, fraction=0.035, pad=0.03)
    colorbar.set_label("Полнота эпизода (0–1)", fontsize=9)
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(length=0, labelsize=8.5)
    _footnote(
        figure,
        "0 — эпизод не упомянут, 1 — передан полностью; среднее по 22 участникам.",
    )
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    _save(figure, "fig2_microplot_retention")


def figure_theme_retention() -> None:
    themes = pd.read_csv(OUTPUTS / "theme_scores.csv")
    pivot = (
        themes.groupby(
            ["theme_id", "theme_title", "theme_order", "timepoint"],
            sort=False,
        )["quality"]
        .mean()
        .unstack("timepoint")
        .reindex(columns=list(TIMEPOINT_ORDER))
        .reset_index()
        .sort_values("theme_order")
    )
    values = pivot[list(TIMEPOINT_ORDER)].to_numpy()
    labels = pivot["theme_title"].tolist()
    cmap = LinearSegmentedColormap.from_list(
        "theme_fidelity",
        ["#F6F1E7", "#D6C6A8", "#96B6A6", "#3C7F89", "#173F5F"],
    )
    figure, axis = plt.subplots(figsize=(6.6, 4.2))
    image = axis.imshow(values, aspect="auto", vmin=0, vmax=1, cmap=cmap)
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            value = values[row, column]
            axis.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=10.5,
                fontweight="bold",
                color="white" if value > 0.58 else "#263238",
            )
    axis.set_xticks(
        range(len(TIMEPOINT_ORDER)),
        [TIMEPOINT_LABELS_RU[timepoint] for timepoint in TIMEPOINT_ORDER],
    )
    axis.set_yticks(range(len(labels)), labels)
    axis.tick_params(length=0, labelsize=9.2)
    axis.set_title("Сохранение тем рассказа", loc="left", pad=14)
    colorbar = figure.colorbar(image, ax=axis, fraction=0.045, pad=0.03)
    colorbar.set_label("Полнота темы (0–1)", fontsize=9)
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(length=0, labelsize=8.5)
    _footnote(
        figure,
        "0 — тема не представлена, 1 — передана полностью; среднее по 22 участникам.",
    )
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    _save(figure, "word_fig6_theme_retention", WORD_DESTINATION)


def figure_auto_microplots() -> None:
    auto_dir = OUTPUTS / "auto_microplots"
    recalls = json.loads((auto_dir / "recalls.json").read_text(encoding="utf-8"))
    evaluation = json.loads((auto_dir / "evaluation.json").read_text(encoding="utf-8"))
    graph = load_story_graph()

    participants: list[str] = []
    counts: dict[tuple[str, str], int] = {}
    for item in recalls:
        code = item["participant_code"]
        if code not in participants:
            participants.append(code)
        counts[(code, item["timepoint"])] = len(item["microplots"])

    figure, (top, bottom) = plt.subplots(
        2,
        1,
        figsize=(6.8, 6.4),
        gridspec_kw={"height_ratios": [1, 1.15]},
    )
    _clean_axis(top)
    x = np.arange(len(participants))
    width = 0.34
    top.bar(
        x - width / 2,
        [counts[(code, "immediate")] for code in participants],
        width,
        color=TOTAL,
        label="Сразу",
    )
    top.bar(
        x + width / 2,
        [counts[(code, "48h")] for code in participants],
        width,
        color=DETAIL,
        label="48 ч",
    )
    for index, code in enumerate(participants):
        for offset, timepoint in [(-width / 2, "immediate"), (width / 2, "48h")]:
            top.text(
                index + offset,
                counts[(code, timepoint)] + 0.12,
                str(counts[(code, timepoint)]),
                ha="center",
                va="bottom",
                fontsize=8.5,
                color=INK,
            )
    top.set_xticks(x, participants)
    top.set_ylim(0, 7)
    top.set_ylabel("Число микросюжетов")
    top.set_xlabel("Участник")
    top.set_title("A. Автоматические микросюжеты в пересказах", loc="left")
    top.legend(loc="upper right", ncol=2, fontsize=8.5)

    _clean_axis(bottom)
    matched = {item["manual_id"]: item for item in evaluation.get("matched", [])}
    manual_order = [
        microplot.id
        for microplot in sorted(graph.microplots, key=lambda item: item.order)
    ]
    short_labels = {
        "mp1": "Обычай",
        "mp2": "Ночь с повязкой",
        "mp3": "Ночное испытание",
        "mp4": "Рассвет",
        "mp5": "Отец",
    }
    labels = [short_labels.get(item, item) for item in manual_order]
    values = [
        matched[item]["similarity"] if item in matched else 0.0
        for item in manual_order
    ]
    colors = [CORE if item in matched else CONTROL for item in manual_order]
    bottom.barh(labels, values, color=colors, height=0.55)
    for index, (item, value) in enumerate(zip(manual_order, values, strict=True)):
        bottom.text(
            min(value + 0.025, 0.97),
            index,
            f"{value:.2f}" if item in matched else "нет соответствия",
            va="center",
            fontsize=8.2,
            color=INK,
        )
    bottom.set_xlim(0, 1)
    bottom.set_xlabel("Семантическое сходство с ручным эпизодом")
    bottom.set_title("B. Сопоставление с ручным графом", loc="left")
    bottom.tick_params(axis="y", labelsize=8.7)
    bottom.invert_yaxis()

    _footnote(
        figure,
        "Пилот: 1 источник и 10 пересказов; Qwen3.5 4B; "
        "сходство — косинусная близость; серый — эпизод без соответствия.",
    )
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    _save(figure, "fig7_auto_pilot")
    _save(figure, "word_fig7_auto_pilot", WORD_DESTINATION)


def figure_semantic() -> None:
    mini = pd.read_csv(OUTPUTS / "semantic_recall_metrics.csv")
    rubert = pd.read_csv(COMPARISON / "semantic_recall_metrics.csv")
    summary = pd.read_csv(OUTPUTS / "participant_summary.csv")
    concordance = pd.read_csv(OUTPUTS / "semantic_rule_correlations.csv")
    rho = concordance.loc[
        (concordance["semantic_metric"] == "gsd_idi_abs")
        & (concordance["rule_metric"] == "idi_abs"),
        "spearman_rho",
    ].iloc[0]
    p_value = concordance.loc[
        (concordance["semantic_metric"] == "gsd_idi_abs")
        & (concordance["rule_metric"] == "idi_abs"),
        "p_value",
    ].iloc[0]

    figure, (left, right) = plt.subplots(
        1,
        2,
        figsize=(10.8, 4.4),
        gridspec_kw={"width_ratios": [1.15, 1]},
    )
    _clean_axis(left)
    x = np.arange(len(TIMEPOINT_ORDER))
    for frame, label, color in [
        (mini, "MiniLM, модель 1", SEMANTIC),
        (rubert, "ruBERT-tiny2, модель 2", RUBERT),
    ]:
        grouped = _mean_ci(frame, "source_similarity")
        left.fill_between(
            x,
            grouped["ci_low"],
            grouped["ci_high"],
            color=color,
            linewidth=0,
            alpha=0.13,
        )
        left.plot(
            x,
            grouped["mean"],
            marker="o",
            markersize=5,
            linewidth=2.1,
            color=color,
            label=label,
        )
    _time_axis(left)
    left.set_ylim(0.55, 0.9)
    left.set_xlabel("Время после прочтения")
    left.set_ylabel("Смысловое сходство (0–1)")
    left.set_title("A. Смысловая близость к оригиналу", loc="left")
    left.legend(loc="center left", bbox_to_anchor=(0.01, 0.52))

    merged = summary[["participant_code", "group", "idi_abs", "gsd_idi_abs"]].copy()
    group_colors = {1: TOTAL, 2: DETAIL}
    for group, group_frame in merged.groupby("group"):
        right.scatter(
            group_frame["idi_abs"],
            group_frame["gsd_idi_abs"],
            s=40,
            color=group_colors.get(group, CONTROL),
            edgecolor="white",
            linewidth=0.8,
            alpha=0.9,
            label=GROUP_LABELS.get(group, f"Группа {group}"),
        )
    _clean_axis(right)
    right.set_xlabel("IDI, потеря по ключевым фразам")
    right.set_ylabel("GSDI, смысловая потеря")
    right.set_title("B. Совпадение двух оценок потери", loc="left")
    p_label = "p < 0.001" if p_value < 0.001 else f"p = {p_value:.3f}"
    right.text(
        0.04,
        0.95,
        f"ρ = {rho:.2f}, {p_label}",
        transform=right.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        color=INK,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 3},
    )
    right.legend(loc="lower right")
    _footnote(
        figure,
        "A — среднее и 95% ДИ; B — 22 участника. ρ — корреляция: 0 — связи нет, "
        "±1 — сильная связь.\nМодель 1 — MiniLM; модель 2 — ruBERT-tiny2.",
    )
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    _save(figure, "fig3_semantic_drift")


def figure_correlation_forest(
    *,
    destination: Path = DESTINATION,
    figsize: tuple[float, float] = (8.7, 5.2),
    label_size: float = 9.5,
    stem: str = "fig4_correlation_overview",
) -> None:
    correlations = pd.read_csv(OUTPUTS / "correlations.csv")
    selected = [
        ("idi_rel", "IDI, снижение полноты (от первого пересказа)", "primary"),
        ("idi_abs", "IDI, потеря информации (от оригинала)", "rule"),
        ("f3_core", "F3, основные события к 48 ч", "rule"),
        ("f3_detail", "F3, детали к 48 ч", "rule"),
        ("gsd_idi_rel", "GSDI, смысловая потеря (от первого пересказа)", "semantic"),
        ("gsd_idi_abs", "GSDI, смысловая потеря (от оригинала)", "semantic"),
        ("gsd_sim_immediate", "Смысловое сходство сразу (sim0)", "semantic"),
        ("word_count_mean", "word_count, длина пересказа", "control"),
    ]
    subset = correlations[
        (correlations["scale"] == "knoks_total")
        & correlations["metric"].isin([item[0] for item in selected])
    ].copy()
    labels = {metric: label for metric, label, _ in selected}
    categories = {metric: category for metric, _, category in selected}
    subset["label"] = subset["metric"].map(labels)
    subset["category"] = subset["metric"].map(categories)
    subset = subset.sort_values("spearman_rho").reset_index(drop=True)
    colors = {
        "primary": PRIMARY,
        "rule": CORE,
        "semantic": SEMANTIC,
        "control": CONTROL,
    }
    y = np.arange(len(subset))

    figure, axis = plt.subplots(figsize=figsize)
    _clean_axis(axis)
    for index, row in subset.iterrows():
        axis.errorbar(
            row["spearman_rho"],
            index,
            xerr=[
                [row["spearman_rho"] - row["ci_low"]],
                [row["ci_high"] - row["spearman_rho"]],
            ],
            fmt="o",
            markersize=6,
            capsize=3,
            linewidth=1.5,
            color=colors[row["category"]],
            ecolor=colors[row["category"]],
            alpha=0.95,
            zorder=3,
        )
    axis.axvline(0, color=INK, linewidth=0.9, alpha=0.6)
    axis.set_yticks(y, subset["label"])
    for tick_label, category in zip(axis.get_yticklabels(), subset["category"]):
        if category == "primary":
            tick_label.set_fontweight("bold")
    axis.set_ylim(-0.7, len(subset) - 0.3)
    axis.set_xlim(-1, 1)
    axis.set_xlabel("Корреляция ρ (95% доверительный интервал)")
    axis.set_title("Связь текстовых признаков с общим баллом КНОКС", loc="left", pad=14)
    axis.tick_params(axis="y", labelsize=label_size)

    _footnote(
        figure,
        "Красный — основной показатель; зелёный — ключевые фразы; "
        "фиолетовый — смысловая оценка; серый — длина текста.\n"
        "ρ — корреляция: 0 — связи нет, ±1 — сильная связь. Справа от нуля — "
        "показатель выше у пациентов с лучшими результатами КНОКС.\n"
        "После поправки на множественные сравнения значимых связей нет; "
        "качество линейной подгонки кривой не включено.\n"
        "sim0 — косинусное сходство исходного текста с первым пересказом "
        "(модель MiniLM).",
    )
    figure.tight_layout(rect=(0, 0.13, 1, 1))
    _save(figure, stem, destination)


def word_semantic_similarity() -> None:
    mini = pd.read_csv(OUTPUTS / "semantic_recall_metrics.csv")
    rubert = pd.read_csv(COMPARISON / "semantic_recall_metrics.csv")
    figure, axis = plt.subplots(figsize=(6.6, 3.6))
    _clean_axis(axis)
    x = np.arange(len(TIMEPOINT_ORDER))
    for frame, label, color in [
        (mini, "MiniLM", SEMANTIC),
        (rubert, "ruBERT-tiny2", RUBERT),
    ]:
        grouped = _mean_ci(frame, "source_similarity")
        axis.fill_between(
            x,
            grouped["ci_low"],
            grouped["ci_high"],
            color=color,
            linewidth=0,
            alpha=0.13,
        )
        axis.plot(
            x,
            grouped["mean"],
            marker="o",
            markersize=4.5,
            linewidth=2,
            color=color,
            label=label,
        )
    _time_axis(axis)
    axis.set_ylim(0.55, 0.9)
    axis.set_xlabel("Время после прочтения")
    axis.set_ylabel("Смысловое сходство (0–1)")
    axis.set_title("Смысловая близость к оригиналу", loc="left")
    axis.legend(loc="center left", bbox_to_anchor=(0.01, 0.52), fontsize=8.5)
    _footnote(figure, "Среднее и 95% ДИ; n = 22.")
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    _save(figure, "word_fig3_semantic_similarity", WORD_DESTINATION)


def word_semantic_agreement() -> None:
    summary = pd.read_csv(OUTPUTS / "participant_summary.csv")
    concordance = pd.read_csv(OUTPUTS / "semantic_rule_correlations.csv")
    row = concordance.loc[
        (concordance["semantic_metric"] == "gsd_idi_abs")
        & (concordance["rule_metric"] == "idi_abs")
    ].iloc[0]
    figure, axis = plt.subplots(figsize=(6.6, 3.7))
    _clean_axis(axis)
    for group, group_frame in summary.groupby("group"):
        axis.scatter(
            group_frame["idi_abs"],
            group_frame["gsd_idi_abs"],
            s=36,
            color={1: TOTAL, 2: DETAIL}.get(group, CONTROL),
            edgecolor="white",
            linewidth=0.7,
            alpha=0.9,
            label=GROUP_LABELS.get(group, f"Группа {group}"),
        )
    axis.set_xlabel("IDI, потеря по ключевым фразам")
    axis.set_ylabel("GSDI, смысловая потеря")
    axis.set_title("Совпадение двух оценок потери", loc="left")
    p_label = "p < 0.001" if row["p_value"] < 0.001 else f"p = {row['p_value']:.3f}"
    axis.text(
        0.04,
        0.95,
        f"ρ = {row['spearman_rho']:.2f}, {p_label}",
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=9.5,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 2},
    )
    axis.legend(loc="lower right", fontsize=8.5)
    _footnote(figure, "ρ — корреляция; n = 22.")
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    _save(figure, "word_fig4_semantic_agreement", WORD_DESTINATION)


def write_captions() -> None:
    DESTINATION.mkdir(parents=True, exist_ok=True)
    captions = """# Подписи к рисункам / 图注

## fig1_retention_dynamics

**Русский:** Рис. 1. Сохранение информации рассказа с течением времени. Показана доля сохранённой информации для всего рассказа, основных событий и деталей; точки — средние значения, полосы — 95% доверительный интервал (n = 22).

**中文：** 图1. 故事信息随时间的保留。展示整段故事、主要情节和细节的信息保留比例；点为均值，阴影为 95% 置信区间（n = 22）。

## fig2_microplot_retention

**Русский:** Рис. 2. Сохранение эпизодов рассказа. В ячейках — средняя полнота эпизода (0–1) по 22 участникам; 0 — эпизод не упомянут, 1 — передан полностью.

**中文：** 图2. 故事情节片段的保留。单元格内为 22 名受试者的平均情节完整度（0–1）；0 表示未提及该片段，1 表示完整复述。

## fig3_semantic_drift

**Русский:** Рис. 3. Смысловая близость к оригиналу и согласованность оценок. A — среднее смысловое сходство для двух независимых моделей (1 — MiniLM, 2 — ruBERT-tiny2); B — совпадение оценки по ключевым фразам и смысловой оценки потери информации (ρ = 0,71, p < 0,001). Полосы — 95% ДИ; n = 22.

**中文：** 图3. 与原文的语义接近度及两种评估的一致性。A：两种独立文本模型（1=MiniLM，2=ruBERT-tiny2）的原文平均语义相似度；B：关键词评估与语义评估所得到的信息损失的吻合程度（ρ = 0.71，p < 0.001）。阴影为 95% 置信区间；n = 22。

## fig4_correlation_overview

**Русский:** Рис. 4. Связь текстовых признаков с общим баллом КНОКС. Точки — коэффициент корреляции ρ, отрезки — 95% доверительный интервал. Красным выделен основной (заранее заданный) показатель. После поправки на множественные сравнения значимых связей нет; качество линейной подгонки кривой не включено, так как это не мера потери информации.

**中文：** 图4. 文本指标与 КНОКС 总分的相关。点为相关系数 ρ，线段为 95% 置信区间；红色为事先设定的主要指标。经多重比较校正后没有显著相关；线性拟合优度未纳入，因为它不是信息丢失的指标。

---

## Как читать графики / 如何读图

**Русский:**

- `Эпизод` — небольшой законченный фрагмент рассказа (например, «отец охраняет сына»).
- `Основные события` — ключевые действия и повороты сюжета; `детали` — уточнения, предметы, ощущения и обстановка.
- Шкалы `0–1`: для сохранения и смыслового сходства 1 — максимум, 0 — ничего; для потерь, наоборот, выше значение означает большую потерю.
- `ρ` — коэффициент корреляции: 0 — связи нет, ±1 — сильная связь. `p` — вероятность случайности; чем меньше, тем меньше случайных объяснений.
- «Оценка по ключевым фразам» — подсчёт заранее описанных смысловых единиц; «смысловая оценка» — сравнение текстов с помощью модели.
- `F` — доля сохранённой информации; `IDI` — интегральный показатель потери; `GSDI` — его смысловой аналог; `F3` — значение через 48 часов.
- КНОКС — клиническая шкала тяжести когнитивных нарушений; большее значение соответствует лучшему состоянию.

**中文：**

- “情节片段”指故事中一个相对完整的小段落（例如“父亲保护儿子”）。
- “主要情节”是核心动作和情节转折；“细节”是修饰、物品、感受和环境信息。
- 0–1 量表：保留度和语义相似度中 1 为最大、0 为完全没有；损失指标则相反，数值越大表示损失越多。
- `ρ` 是相关系数：0 表示无相关，±1 表示强相关。`p` 是随机偶然性的概率，越小越不可能是偶然。
- “关键词评估”是按预先写好的意义单元计数；“语义评估”是用文本模型比较意思是否接近。
- `F` 是信息保留比例；`IDI` 是信息损失的积分指标；`GSDI` 是其语义版本；`F3` 是 48 小时后的数值。
- КНОКС 是认知障碍严重程度的临床量表，分数越高表示状态越好。

---

## Соответствие полям кода / 与代码字段对应

| В графике / 图中 | В коде / 代码 |
|---|---|
| F общая | `f_abs` |
| F ядро | `f_core` |
| F детали | `f_detail` |
| IDI, относительная потеря | `idi_rel` |
| IDI, абсолютная потеря | `idi_abs` |
| F3, основные события | `f3_core` |
| F3, детали | `f3_detail` |
| GSDI, относительная потеря | `gsd_idi_rel` |
| GSDI, абсолютная потеря | `gsd_idi_abs` |
| Смысловое сходство сразу (sim0) | `gsd_sim_immediate` |
| word_count | `word_count_mean` |
| mp1–mp5 | `microplot_id` |

---

Файлы / 文件：PNG (300 dpi) и SVG для каждого рисунка; исходные данные — в `outputs/`.
"""
    (DESTINATION / "captions.md").write_text(captions, encoding="utf-8")


def main() -> None:
    apply_style()
    figure_retention()
    figure_microplots()
    figure_theme_retention()
    figure_auto_microplots()
    figure_semantic()
    figure_correlation_forest()
    word_semantic_similarity()
    word_semantic_agreement()
    figure_correlation_forest(
        destination=WORD_DESTINATION,
        figsize=(6.6, 5.2),
        label_size=8.3,
        stem="word_fig5_correlation_overview",
    )
    write_captions()
    print(f"Wrote document figures to {DESTINATION}")


if __name__ == "__main__":
    main()
