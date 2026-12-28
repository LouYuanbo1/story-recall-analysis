from __future__ import annotations

import pandas as pd

from ..analysis.registry import PRIMARY_METRIC
from ..metrics.timepoints import TIMEPOINT_LABELS_RU, TIMEPOINT_ORDER
from ..story.graph import StoryGraph


def _mean_by_time(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    means = frame.groupby("timepoint")[columns].mean().reindex(list(TIMEPOINT_ORDER))
    means.index = [TIMEPOINT_LABELS_RU[timepoint] for timepoint in means.index]
    return means.reset_index(names="Время")


def _markdown_table(frame: pd.DataFrame, floatfmt: str = ".3f") -> str:
    if frame.empty:
        return "_нет данных_"
    return frame.to_markdown(index=False, floatfmt=floatfmt)


def build_report(
    tables,
    correlations: pd.DataFrame,
    time_effects: pd.DataFrame,
    time_posthoc: pd.DataFrame,
    graph: StoryGraph,
    semantic_rule_correlations: pd.DataFrame | None = None,
    theme_correlations: pd.DataFrame | None = None,
) -> str:
    recall = tables.recall
    units = tables.units
    summary = tables.summary
    microplots = tables.microplots
    tags = tables.tags
    themes = tables.themes

    dynamics = _mean_by_time(
        recall,
        [
            "f_abs",
            "f_core",
            "f_detail",
            "f_strict",
            "f_lenient",
            "partial_share",
            "lexical_coverage",
        ],
    )
    dynamics.columns = [
        "Время",
        "F общая",
        "F ядро",
        "F детали",
        "F строгий",
        "F мягкий",
        "Доля частичных",
        "Лексическое покрытие",
    ]
    primary = correlations[correlations["is_primary"]].iloc[0]
    top_effects = time_effects.sort_values("p_value").head(3)
    overall_effect = time_effects[time_effects["metric"] == "f_abs"].iloc[0]

    unit_table = (
        units.groupby(["unit_id", "unit_title", "level", "timepoint"], sort=False)[
            "status"
        ]
        .mean()
        .unstack("timepoint")
        .reindex(columns=list(TIMEPOINT_ORDER))
        .reset_index()
    )
    unit_table["change_48h"] = unit_table["48h"] - unit_table["immediate"]
    unit_table = unit_table.sort_values("48h")
    unit_table = unit_table.rename(
        columns={
            "unit_id": "ID",
            "unit_title": "Единица",
            "level": "Уровень",
            "immediate": "Сразу",
            "48h": "48 ч",
            "change_48h": "Δ 48 ч",
        }
    )

    microplot_table = (
        microplots.groupby(
            ["microplot_id", "microplot_title", "timepoint"], sort=False
        )["quality"]
        .mean()
        .unstack("timepoint")
        .reindex(columns=list(TIMEPOINT_ORDER))
        .reset_index()
    )
    microplot_table = microplot_table.rename(
        columns={
            "microplot_id": "ID",
            "microplot_title": "Микросюжет",
            "immediate": "Сразу",
            "40min": "40 мин",
            "4h": "4 ч",
            "48h": "48 ч",
        }
    )
    tag_table = (
        tags.groupby(["tag", "timepoint"], sort=False)["quality"]
        .mean()
        .unstack("timepoint")
        .reindex(columns=list(TIMEPOINT_ORDER))
        .reset_index()
    )
    tag_table["change"] = tag_table["48h"] - tag_table["immediate"]
    tag_table = tag_table.sort_values("change")
    tag_table = tag_table.rename(
        columns={
            "tag": "Метка",
            "immediate": "Сразу",
            "40min": "40 мин",
            "4h": "4 ч",
            "48h": "48 ч",
            "change": "Δ",
        }
    )

    theme_table = (
        themes.groupby(["theme_id", "theme_title", "timepoint"], sort=False)["quality"]
        .mean()
        .unstack("timepoint")
        .reindex(columns=list(TIMEPOINT_ORDER))
        .reset_index()
    )
    if not theme_table.empty:
        theme_table["change_48h"] = (
            theme_table["48h"] - theme_table["immediate"]
        )
        theme_table = theme_table.sort_values("change_48h")
    theme_table = theme_table.rename(
        columns={
            "theme_id": "ID",
            "theme_title": "Тема",
            "immediate": "Сразу",
            "40min": "40 мин",
            "4h": "4 ч",
            "48h": "48 ч",
            "change_48h": "Δ 48 ч",
        }
    )
    theme_change_sentence = ""
    if not theme_table.empty:
        weakest = theme_table.iloc[0]
        strongest = theme_table.iloc[-1]
        theme_change_sentence = (
            f"Наиболее заметное снижение: тема «{weakest['Тема']}» "
            f"({weakest['Сразу']:.3f} → {weakest['48 ч']:.3f}); "
            f"наиболее устойчива или улучшается тема «{strongest['Тема']}» "
            f"({strongest['Сразу']:.3f} → {strongest['48 ч']:.3f})."
        )

    theme_semantic_table = None
    theme_semantic_recall = getattr(tables, "theme_semantic_recall", None)
    if theme_semantic_recall is not None and not theme_semantic_recall.empty:
        theme_semantic_table = (
            theme_semantic_recall.groupby(
                ["theme_id", "theme_title", "timepoint"], sort=False
            )["theme_semantic_similarity"]
            .mean()
            .unstack("timepoint")
            .reindex(columns=list(TIMEPOINT_ORDER))
            .reset_index()
        )
        theme_semantic_table = theme_semantic_table.rename(
            columns={
                "theme_id": "ID",
                "theme_title": "Тема",
                "immediate": "Сразу",
                "40min": "40 мин",
                "4h": "4 ч",
                "48h": "48 ч",
            }
        )

    semantic_recall = getattr(tables, "semantic_recall", None)
    semantic_lines: list[str] = []
    if semantic_recall is not None:
        semantic_dynamics = _mean_by_time(
            semantic_recall,
            [
                "source_similarity",
                "absolute_drift",
                "relative_retention",
                "relative_loss",
                "adjacent_similarity",
            ],
        )
        semantic_dynamics.columns = [
            "Время",
            "Сходство с оригиналом",
            "Абсолютный дрейф",
            "Относительное удержание",
            "Относительная потеря",
            "Сходство соседних пересказов",
        ]
        model_name = getattr(tables, "embedding_model", None) or "Sentence-Transformers"
        semantic_lines = [
            "## Глобальный семантический дрейф",
            "",
            f"- Модель: `{model_name}`.",
            f"- Сходство с оригиналом: "
            f"{summary['gsd_sim_immediate'].mean():.3f} сразу → "
            f"{summary['gsd_sim_48h'].mean():.3f} через 48 ч.",
            f"- GSDI (относительная потеря): среднее "
            f"{summary['gsd_idi_rel'].mean():.3f}; GSDI (абсолютная потеря): "
            f"{summary['gsd_idi_abs'].mean():.3f}.",
            f"- Средний наклон сходства к log-времени: "
            f"{summary['gsd_slope'].mean():.3f}.",
            "",
            _markdown_table(semantic_dynamics),
            "",
            "![Глобальный семантический дрейф](figures/semantic_drift.png)",
            "",
        ]
        if (
            semantic_rule_correlations is not None
            and not semantic_rule_correlations.empty
        ):
            concordance = semantic_rule_correlations[
                [
                    "semantic_label",
                    "rule_label",
                    "n",
                    "spearman_rho",
                    "p_value",
                    "p_fdr",
                ]
            ].copy()
            concordance.columns = [
                "Семантический показатель",
                "Правиловый показатель",
                "n",
                "ρ",
                "p",
                "p (FDR)",
            ]
            semantic_lines.extend(
                [
                    "Согласованность семантических и правиловых метрик:",
                    "",
                    _markdown_table(concordance),
                    "",
                ]
            )

    theme_correlation_lines: list[str] = []
    if theme_correlations is not None and not theme_correlations.empty:
        theme_top = theme_correlations.sort_values("p_value").head(10).copy()
        theme_top["95% CI"] = theme_top.apply(
            lambda row: f"{row['ci_low']:.2f}…{row['ci_high']:.2f}", axis=1
        )
        theme_top = theme_top[
            [
                "metric_label",
                "scale_label",
                "n",
                "spearman_rho",
                "p_value",
                "p_fdr",
                "95% CI",
            ]
        ]
        theme_top.columns = [
            "Показатель",
            "Шкала",
            "n",
            "ρ",
            "p",
            "p (FDR)",
            "95% ДИ",
        ]
        theme_correlation_lines = [
            "Связь тем с КНОКС (поисковый анализ; полная таблица — "
            "`theme_correlations.csv`):",
            "",
            _markdown_table(theme_top),
            "",
        ]

    correlations_sorted = correlations.sort_values("p_value")
    top_correlations = correlations_sorted.head(10).copy()
    top_correlations["95% CI"] = top_correlations.apply(
        lambda row: f"{row['ci_low']:.2f}…{row['ci_high']:.2f}", axis=1
    )
    top_correlations = top_correlations[
        [
            "metric_label",
            "scale_label",
            "n",
            "spearman_rho",
            "p_value",
            "p_fdr",
            "95% CI",
        ]
    ]
    top_correlations.columns = [
        "Показатель",
        "Шкала",
        "n",
        "ρ",
        "p",
        "p (FDR)",
        "95% ДИ",
    ]

    primary_line = (
        f"Основная гипотеза: связь `{PRIMARY_METRIC}` с общей суммой КНОКС. "
        f"Получено ρ = {primary['spearman_rho']:.3f}, p = {primary['p_value']:.4f}, "
        f"95% ДИ = [{primary['ci_low']:.3f}; {primary['ci_high']:.3f}]."
    )
    if primary["expected_direction"] == "negative":
        primary_line += (
            " Ожидаемое направление: отрицательное (чем тяжелее, тем выше потеря)."
        )

    fdr_significant = correlations[correlations["p_fdr"] < 0.05]
    fdr_text = (
        "После поправки FDR значимых связей нет."
        if fdr_significant.empty
        else "После поправки FDR остаются связи: "
        + ", ".join(
            f"{row.metric_label} × {row.scale_label} (q={row.p_fdr:.3f})"
            for row in fdr_significant.itertuples()
        )
    )
    semantic_caveat = (
        []
        if semantic_recall is None
        else [
            "Связи с GSD R² следует интерпретировать как вспомогательные: "
            "R² измеряет качество линейной аппроксимации траектории, а не "
            "направление или величину семантического дрейфа.",
            "",
        ]
    )

    lines = [
        "# Анализ удержания содержания при пересказах",
        "",
        "## Данные и метод",
        "",
        f"- Участников: {summary.shape[0]}; пересказов: {recall.shape[0]}.",
        f"- Справочная история: «{graph.title}».",
        (
            f"- Граф истории: {len(graph.scenes)} сцены, "
            f"{len(graph.microplots)} микросюжетов, "
            f"{len(graph.units)} единиц, суммарный вес {graph.total_weight:g}."
        ),
        (
            "- Суммарный вес 31 получается из авторских весов: "
            "7 единиц по 3, 3 единицы по 2 и 4 единицы по 1 "
            "(7 × 3 + 3 × 2 + 4 × 1 = 31)."
        ),
        (
            "- Эталонный граф задан автором вручную; программа автоматически "
            "сопоставляет с ним каждый пересказ. Граф не является экспертной "
            "разметкой."
        ),
        "- Единица оценивается как 1 (полное совпадение), 0.5 (частичное) или 0 (отсутствие).",
        (
            "- Оценку выставляет программа: поиск ключевых элементов, проверка "
            "опорного элемента, отрицания и исключающих шаблонов; 1 — все "
            "обязательные элементы, 0.5 — достигнут порог частичного совпадения, "
            "0 — иначе."
        ),
        (
            "- `F_t` — взвешенная точность к моменту t; `IDI` — "
            "нормированная площадь под кривой относительной потери в логарифмическом времени."
        ),
        (
            "- `GSDI` (Global Semantic Drift Index) — та же интегральная логика, "
            "но на косинусном сходстве: sim_t = cos(e(S), e(R_t)); "
            "относительный GSDI делит sim_t на sim_0."
        ),
        "- КНОКС: меньшее значение означает более выраженное нарушение.",
        "- Канонический ID: `ЖНВ`; клиническая строка `ЯНН` сохранена как источник.",
        "",
        "## Динамика по времени",
        "",
        _markdown_table(dynamics),
        "",
        "Наибольшие эффекты Фридмана: "
        + "; ".join(
            f"{row.metric_label}: χ²={row.friedman_chi2:.2f}, p={row.p_value:.3f}"
            for row in top_effects.itertuples()
        )
        + ".",
        "",
        (
            f"Для основной метрики F общей: χ²={overall_effect['friedman_chi2']:.2f}, "
            f"p={overall_effect['p_value']:.3f}."
        ),
        "",
        "![Динамика удержания](figures/retention_curve.png)",
        "",
        "## Интегральный показатель",
        "",
        (
            f"- IDI (относительная потеря): среднее {summary['idi_rel'].mean():.3f}, "
            f"медиана {summary['idi_rel'].median():.3f}, диапазон "
            f"[{summary['idi_rel'].min():.3f}; {summary['idi_rel'].max():.3f}]."
        ),
        (
            f"- Отрицательные значения IDI означают, что к 48 ч текст стал полнее, "
            f"чем при первом пересказе; таких участников: "
            f"{int((summary['idi_rel'] < 0).sum())} из {summary.shape[0]}."
        ),
        f"- F3 (абсолютная точность к 48 ч): среднее {summary['f3_abs'].mean():.3f}.",
        (
            f"- F3 ядра: {summary['f3_core'].mean():.3f}; F3 деталей: "
            f"{summary['f3_detail'].mean():.3f}."
        ),
        "",
        "## Связь с КНОКС",
        "",
        primary_line,
        "",
        fdr_text,
        "",
        *semantic_caveat,
        "Наиболее заметные связи (полная таблица — в `correlations.csv`):",
        "",
        _markdown_table(top_correlations),
        "",
        (
            "Число слов ожидаемо связано с КНОКС и может отражать общую речевую "
            "продуктивность; это следует учитывать при интерпретации остальных связей."
        ),
        "",
        "![IDI и КНОКС](figures/idi_vs_knoks.png)",
        "",
        "## Что удерживается и что теряется",
        "",
        "Наиболее низкие средние показатели к 48 ч:",
        "",
        _markdown_table(
            unit_table[["ID", "Единица", "Уровень", "Сразу", "48 ч", "Δ 48 ч"]].head(7)
        ),
        "",
        "Средняя точность по микросюжетам:",
        "",
        _markdown_table(microplot_table),
        "",
        "![Карта удержания](figures/unit_retention_heatmap.png)",
        "",
        "## Семантические профили",
        "",
        "Метки с наиболее отрицательным изменением от первого пересказа к 48 ч:",
        "",
        _markdown_table(tag_table.head(10)),
        "",
        *semantic_lines,
        "## Тематическая семантика",
        "",
        "Тема — набор релевантных смысловых единиц, а не отдельный обученный "
        "классификатор. Это авторская операционализация, которая требует "
        "экспертной проверки.",
        "",
        "Средняя полнота тем по времени:",
        "",
        _markdown_table(theme_table),
        "",
        theme_change_sentence,
        "",
        "![Динамика сохранения тем](figures/theme_profiles.png)",
        "",
        *(
            [
                "Среднее смысловое сходство с эталонными цитатами темы "
                "(максимум по предложениям):",
                "",
                _markdown_table(theme_semantic_table),
                "",
            ]
            if theme_semantic_table is not None
            else []
        ),
        *theme_correlation_lines,
        "## Ограничения",
        "",
        (
            "- Выборка мала (n=22), отсутствует контрольная группа; это корреляционный, "
            "а не диагностический анализ."
        ),
        (
            "- Разметка справочного графа и пороги совпадения являются измерительным "
            "решением и требуют экспертной проверки."
        ),
        (
            "- Тематические группы заданы автором; смысловое сходство темы "
            "рассчитывается как максимум по предложениям и чувствительно к объёму "
            "пересказа."
        ),
        "- КНОКС и субтесты имеют узкий диапазон; после FDR связи могут не сохраняться.",
        (
            "- Часть изменений может отражать эффект повторного извлечения, а не только "
            "консолидацию."
        ),
        "",
        "## Файлы",
        "",
        "- `recall_metrics.csv` — показатели по участнику и времени.",
        "- `participant_summary.csv` — сводка по участнику.",
        "- `unit_scores.csv` — оценки по единицам.",
        "- `unit_metadata.csv` — справочные единицы, веса и семантические требования.",
        "- `microplot_scores.csv` — оценки по микросюжетам.",
        "- `tag_scores.csv` — оценки по семантическим меткам.",
        "- `theme_scores.csv` — оценки по тематическим группам.",
        "- `theme_summary.csv` — сводка по темам на участника.",
        "- `theme_summary_long.csv` — та же сводка в длинном формате.",
        "- `theme_correlations.csv` — поисковые связи тем с КНОКС.",
        "- `correlations.csv` — все корреляции с КНОКС.",
        "- `time_effects.csv`, `time_posthoc.csv` — анализ времени.",
        "- `semantic_recall_metrics.csv`, `semantic_summary.csv`, "
        "`semantic_rule_correlations.csv`, `figures/semantic_drift.png` — "
        "при включённом `--with-embeddings`.",
        "- `theme_semantic_recall_metrics.csv` — смысловые оценки тем; "
        "создаётся при включённых embeddings.",
        "- `run_manifest.json` — версии, хеши данных/конфигурации, seed и "
        "параметры запуска.",
        "",
    ]

    return "\n".join(lines) + "\n"
