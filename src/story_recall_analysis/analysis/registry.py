from __future__ import annotations

from dataclasses import dataclass

from ..story.graph import StoryGraph


@dataclass(frozen=True)
class MetricSpec:
    id: str
    label: str
    direction: str = ""
    primary: bool = False
    family: str = "core"


PRIMARY_METRIC = "idi_rel"
PRIMARY_SCALE = "knoks_total"
DEFAULT_BOOTSTRAP_SEED = 20261225


CORE_METRICS: tuple[MetricSpec, ...] = (
    MetricSpec("idi_rel", "IDI, относительная потеря", "negative", True, "dynamics"),
    MetricSpec("idi_abs", "IDI, абсолютная потеря", "negative", False, "dynamics"),
    MetricSpec("idi_core", "IDI, ядро", "negative", False, "dynamics"),
    MetricSpec("idi_detail", "IDI, детали", "negative", False, "dynamics"),
    MetricSpec("idi_strict", "IDI, строгий", "negative", False, "dynamics"),
    MetricSpec("f0_abs", "F0, точность", "positive", False, "fidelity"),
    MetricSpec("f3_abs", "F3, точность", "positive", False, "fidelity"),
    MetricSpec("f3_core", "F3, ядро", "positive", False, "fidelity"),
    MetricSpec("f3_detail", "F3, детали", "positive", False, "fidelity"),
    MetricSpec(
        "final_loss_rel",
        "Потеря к 48 ч, относительная",
        "negative",
        False,
        "dynamics",
    ),
    MetricSpec(
        "final_loss_detail_rel",
        "Потеря деталей к 48 ч",
        "negative",
        False,
        "dynamics",
    ),
    MetricSpec(
        "partial_share_mean",
        "Доля частичных совпадений",
        "negative",
        False,
        "dynamics",
    ),
    MetricSpec(
        "lexical_coverage_mean",
        "Лексическое покрытие",
        "positive",
        False,
        "lexical",
    ),
    MetricSpec("word_count_mean", "Среднее число слов", "positive", False, "control"),
    MetricSpec(
        "gsd_sim_immediate",
        "GSD: сходство сразу",
        "positive",
        False,
        "semantic",
    ),
    MetricSpec(
        "gsd_sim_48h",
        "GSD: сходство к 48 ч",
        "positive",
        False,
        "semantic",
    ),
    MetricSpec(
        "gsd_mean_similarity",
        "GSD: среднее сходство",
        "positive",
        False,
        "semantic",
    ),
    MetricSpec(
        "gsd_adjacent_mean",
        "GSD: сходство соседних пересказов",
        "positive",
        False,
        "semantic",
    ),
    MetricSpec(
        "gsd_idi_rel",
        "GSDI, относительная потеря",
        "negative",
        False,
        "semantic",
    ),
    MetricSpec(
        "gsd_idi_abs",
        "GSDI, абсолютная потеря",
        "negative",
        False,
        "semantic",
    ),
    MetricSpec(
        "gsd_final_loss_rel",
        "GSD: относительная потеря к 48 ч",
        "negative",
        False,
        "semantic",
    ),
    MetricSpec(
        "gsd_final_loss_abs",
        "GSD: абсолютная потеря к 48 ч",
        "negative",
        False,
        "semantic",
    ),
    MetricSpec(
        "gsd_slope",
        "GSD: наклон к log-времени",
        "negative",
        False,
        "semantic",
    ),
    MetricSpec(
        "gsd_r2",
        "GSD: R² линейной аппроксимации",
        "",
        False,
        "semantic",
    ),
)


def core_metrics() -> tuple[MetricSpec, ...]:
    return CORE_METRICS


def theme_metrics(
    graph: StoryGraph,
    *,
    include_semantic: bool = False,
) -> list[MetricSpec]:
    metrics: list[MetricSpec] = []
    for theme in sorted(graph.themes, key=lambda item: item.order):
        prefix = f"theme_{theme.id}"
        metrics.extend(
            [
                MetricSpec(
                    f"{prefix}_idi_rel",
                    f"Тема «{theme.title}»: относительная потеря",
                    "negative",
                    False,
                    "theme",
                ),
                MetricSpec(
                    f"{prefix}_idi_abs",
                    f"Тема «{theme.title}»: абсолютная потеря",
                    "negative",
                    False,
                    "theme",
                ),
            ]
        )
        if include_semantic:
            metrics.extend(
                [
                    MetricSpec(
                        f"{prefix}_semantic_idi_rel",
                        f"Тема «{theme.title}»: смысловая относительная потеря",
                        "negative",
                        False,
                        "theme_semantic",
                    ),
                    MetricSpec(
                        f"{prefix}_semantic_idi_abs",
                        f"Тема «{theme.title}»: смысловая абсолютная потеря",
                        "negative",
                        False,
                        "theme_semantic",
                    ),
                ]
            )
    return metrics


def metric_map(metrics: tuple[MetricSpec, ...] | list[MetricSpec]) -> dict[str, MetricSpec]:
    return {metric.id: metric for metric in metrics}
